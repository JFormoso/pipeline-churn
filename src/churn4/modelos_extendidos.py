"""Modelos v5 y v6b: entrenamiento mensual, sin intervenir en las decisiones.
Las matrices reproducen los experimentos de 2019. La fuente de datos y el
estado de destino pueden separarse para una prueba retrospectiva de solo lectura.
"""
from __future__ import annotations
import time
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from . import calendario as cal, features, longitudinal as L, produccion as P, target
from .almacen import FugaTemporal
from .config import huella
from .ingesta import leer_esquema

VERSION = 1
MODELOS = ("v5", "v6b")
DESDE_PRODUCCION = 202001

def matriz_v5(fuente, destino, cfg, cache, meses, origen, decision, con_target, opcion='negativo'):
    col_id, col_mes = cfg['columnas']['id'], cfg['columnas']['mes']
    sub = features.carpeta(cfg, 'v3', origen)
    if origen > decision or any(m > decision or (con_target and not cal.target_maduro(m, decision)) for m in meses):
        raise ValueError('Matriz con origen futuro')
    vista = fuente.vista(decision)
    # Tamaños desde las tablas longitudinales; asignar X una sola vez.
    ids_por_mes = [destino.leer('longitudinal', m, cache, [col_id])[col_id].to_numpy() for m in meses]
    n_total = sum(map(len, ids_por_mes))
    X = None
    ys, ws, ids_out = [], [], []
    inicio = 0
    for m, ids_long in zip(meses, ids_por_mes):
        base = vista.leer('features', m, sub)
        if base[col_id].duplicated().any() or base[col_id].isna().any() or not base[col_mes].eq(m).all():
            raise ValueError(f'Matriz v3 inválida: {m}')
        base = base.set_index(col_id)
        lon = destino.leer('longitudinal', m, cache).set_index(col_id)
        if not lon.index.is_unique or lon.index.hasnans or len(base) != len(lon) or not base.index.isin(lon.index).all():
            raise ValueError(f'Clientes distintos entre matrices en {m}')
        lon = lon.reindex(base.index)
        nombres_base = [v for v in base if v != col_mes]
        # No reintroducir una variable descartada por v3 en este origen.
        nombres_lon = [v for v in lon if v.startswith('long6_meses_') or
                       (v.startswith('long6__') and v.split('__')[1] in nombres_base)]
        nombres = nombres_base + nombres_lon
        if len(nombres) != len(set(nombres)) or len(nombres_lon) <= 2 or set(nombres) & {'clase_ternaria', 'madura_en'}:
            raise ValueError('Columnas longitudinales vacías o duplicadas')
        if X is None:
            nombres_ref = nombres
            X = np.empty((n_total, len(nombres)), np.float32)
        elif nombres != nombres_ref:
            raise ValueError('Esquema distinto entre meses del fold')
        ids = base.index.to_numpy()
        if con_target:
            et = vista.etiquetas(m).set_index(col_id)
            if (not et.index.is_unique or et.index.hasnans or len(et) != len(base)
                    or not base.index.isin(et.index).all() or not et['madura_en'].eq(cal.mes_madurez(m)).all()):
                raise ValueError(f'Etiquetas no alineadas en {m}')
            clase = et.loc[base.index, 'clase_ternaria']
            if not clase.isin(['CONTINUA', 'BAJA+1', 'BAJA+2']).all():
                raise ValueError('Clase inesperada')
            mask, y, w = target.binario(clase, opcion)
            ys.append(y); ws.append(w)
        else:
            mask = np.ones(len(base), dtype=bool)
        n = int(mask.sum())
        X[inicio:inicio+n, :len(nombres_base)] = base[nombres_base].to_numpy(dtype=np.float32)[mask]
        X[inicio:inicio+n, len(nombres_base):] = lon[nombres_lon].to_numpy(dtype=np.float32)[mask]
        ids_out.append(ids[mask])
        inicio += n
    return X[:inicio], np.concatenate(ys) if con_target else None, np.concatenate(ws) if con_target else None, np.concatenate(ids_out), nombres_ref


def matriz_v6(fuente, cfg, meses, origen, decision, con_target):
    """Mismo orden de filas y columnas de v4, solo lectura de matrices cacheadas."""
    if origen > decision or any(m > decision or (con_target and not cal.target_maduro(m,decision)) for m in meses):
        raise ValueError('Fold con información futura')
    col_id, col_mes = cfg['columnas']['id'], cfg['columnas']['mes']
    vista = fuente.vista(decision)
    sub = features.carpeta(cfg,'v4',origen)
    partes, ids, clases = [], [], []
    nombres_ref = None
    for m in meses:
        f = vista.leer('features',m,sub)
        if f[col_id].isna().any() or f[col_id].duplicated().any() or not f[col_mes].eq(m).all():
            raise ValueError(f'Matriz v4 inválida: {m}')
        nombres = [c for c in f if c not in (col_id,col_mes)]
        if len(nombres) != len(set(nombres)) or 'clase_ternaria' in nombres:
            raise ValueError('Features duplicadas o target presente')
        if nombres_ref is None:
            nombres_ref = nombres
        elif nombres_ref != nombres:
            raise ValueError('Esquemas distintos en el fold')
        if con_target:
            et = vista.etiquetas(m)
            if et[col_id].isna().any() or et[col_id].duplicated().any() or len(et)!=len(f):
                raise ValueError(f'Etiquetas inválidas: {m}')
            if not et['madura_en'].eq(cal.mes_madurez(m)).all() or not f[col_id].isin(et[col_id]).all():
                raise ValueError(f'Etiquetas no alineadas o madurez inválida: {m}')
            clase = et.set_index(col_id).loc[f[col_id], 'clase_ternaria']
            if not clase.isin(['CONTINUA','BAJA+1','BAJA+2']).all():
                raise ValueError('Clase desconocida')
            clases.append(clase.to_numpy())
        partes.append(f[nombres].to_numpy(dtype=np.float32))
        ids.append(f[col_id].to_numpy())
    return np.concatenate(partes), np.concatenate(clases) if con_target else None, np.concatenate(ids), nombres_ref


def objetivos(clases, opcion):
    mask, y, w = target.binario(pd.Series(clases), opcion)
    if not mask.all():
        raise ValueError('v6a y v6b deben entrenar con exactamente las mismas filas')
    return y,w

def cargar_spec(cfg):
    ruta = Path(cfg['_ruta']).resolve().parent / cfg.get('modelos_extendidos', {}).get('archivo_longitudinal', 'longitudinal.toml')
    with ruta.open('rb') as f:
        return tomllib.load(f)


def ventana(estado, cfg, modelo, mes):
    if modelo not in MODELOS:
        raise ValueError(f'Modelo no admitido: {modelo}')
    c = cfg['calendario']
    if (c['ventana_desde'], c['ventana_hasta']) != (7, 2):
        raise ValueError('La ventana de v3/v4 debe ser de seis meses')
    desde = 7 if modelo == 'v5' else 4
    v = cal.verificar_ventana(mes, set(estado.vista(mes).meses_etiquetados()), desde, 2)
    if not v['completa']:
        raise RuntimeError(f'Ventana incompleta para {modelo} {mes}: {v["faltan"]}')
    return v['efectivos']


def identidad_fuente(fuente):
    """Identidad lógica persistente, no una ruta de lectura. Legacy: ruta física."""
    ruta = fuente.raiz / '.identidad_fuente.json'
    if not ruta.exists():
        return str(fuente.raiz.resolve())
    identidad = json.loads(ruta.read_text()).get('identidad')
    if not isinstance(identidad, str) or not identidad:
        raise ValueError('Identidad de fuente inválida')
    return identidad


def modelo_base(fuente, destino, cfg, modelo, mes, hilos=None, *, retrospectivo=False, replay_historico=False):
    """Lee matrices de la fuente, guarda solo en destino. No usa scores previos.
    En un replay 2019 los scores se etiquetan desarrollo, nunca producción.
    """
    if replay_historico:
        from .stacking_general import replay_admitido
        if retrospectivo or not replay_admitido(cfg, mes) or hilos != cfg['integracion']['hilos']:
            raise FugaTemporal('Replay histórico no autorizado')
    if mes < DESDE_PRODUCCION and not (retrospectivo or replay_historico):
        raise FugaTemporal('v5/v6b antes de 202001 requiere replay retrospectivo explícito')
    if cfg['features'].get('rezago_rotura_por_cliente', False):
        raise ValueError('Usar tratamiento de roturas del baseline')
    train = ventana(fuente, cfg, modelo, mes)
    origen = cfg['calendario']['origen_listas_produccion']
    if origen > mes:
        raise FugaTemporal('Lista de features futura')
    base = 'v3' if modelo == 'v5' else 'v4'
    e = P.elegido(fuente, base, mes)
    esperado = 'positivo_0.5' if modelo == 'v5' else 'positivo_0.25'
    if e['opcion_baja1'] != esperado:
        raise ValueError(f'Tratamiento BAJA+1 inesperado para {base}')
    e = {**e, 'opcion_baja1': esperado if modelo == 'v5' else 'negativo'}
    seleccion, cache = None, None
    if modelo == 'v5':
        spec = cargar_spec(cfg)
        seleccion, ausentes = L.seleccionar(leer_esquema(fuente), spec)
        cache = huella('longitudinal', L.VERSION, cfg['roturas'], cfg['columnas'],
                       cfg['calendario']['primer_mes'], spec, seleccion, identidad_fuente(fuente))
    tipo = 'replay' if replay_historico else ('desarrollo' if retrospectivo else 'produccion')
    meta = P._procedencia(cfg, modelo, e, train, origen, mes, tipo)
    meta.update(huella=huella('extendido', VERSION, meta['huella'], tipo, cache, hilos,
                              identidad_fuente(fuente)), fuente_features=base,
                definicion_experimental_hasta=201912, ventana_completa=True)
    if replay_historico:
        meta['hilos'] = hilos
    if cache is not None:
        meta.update(longitudinal=cache, variables_longitudinales=seleccion, ausentes=ausentes)
    if P._ya_hecho(destino, modelo, mes, meta):
        anterior = json.loads(P._ruta_meta(destino, modelo, mes).read_text())
        return {'modelo': modelo, 'reutilizado': True, 'segundos': {}, 'n_features': anterior['n_features']}
    if destino.existe('scores', mes, modelo) or P._ruta_meta(destino, modelo, mes).exists():
        raise RuntimeError(f'Score parcial de {modelo} {mes}: revisar sin sobrescribir')
    t0 = time.perf_counter()
    if modelo == 'v5':
        for j in [*train, mes]:
            if not destino.existe('longitudinal', j, cache):
                lon = L.construir(fuente, cfg, j, seleccion)
                destino.escribir_una_vez(lon, 'longitudinal', j, cache)
        X, y, w, _, nombres = matriz_v5(fuente, destino, cfg, cache, train, origen, mes, True, e['opcion_baja1'])
        Xt, _, _, ids, nt = matriz_v5(fuente, destino, cfg, cache, [mes], origen, mes, False)
    else:
        X, clases, _, nombres = matriz_v6(fuente, cfg, train, origen, mes, True)
        Xt, _, ids, nt = matriz_v6(fuente, cfg, [mes], origen, mes, False)
        y, w = objetivos(clases, e['opcion_baja1'])
    if nombres != nt or len(np.unique(y)) != 2:
        raise ValueError('Esquema train/test diferente o target de una clase')
    matrices = round(time.perf_counter() - t0, 3)
    score, seg = P._entrenar_y_puntuar(cfg, e, X, y, w, Xt, hilos)
    if not np.isfinite(score).all() or not ((0 <= score) & (score <= 1)).all():
        raise ValueError('Score inválido')
    seg = {'matrices': matrices, **seg}
    meta.update(filas_entrenamiento=len(y), filas_puntuadas=len(ids), n_features=len(nombres), segundos=seg)
    P._guardar(destino, cfg, modelo, mes, ids, score, meta)
    return {'modelo': modelo, 'reutilizado': False, 'segundos': seg,
            'filas_entrenamiento': len(y), 'n_features': len(nombres)}
