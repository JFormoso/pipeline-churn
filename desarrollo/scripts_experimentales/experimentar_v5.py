#!/usr/bin/env python3
"""Experimento v5 de desarrollo, 2019. No modifica estados originales ni producción."""
from __future__ import annotations
import argparse
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from churn4 import calendario as cal, features, longitudinal as L, produccion as P, target
from churn4.almacen import Estado
from churn4.config import cargar, huella
from churn4.ingesta import leer_esquema
from comparar_scores_2019 import ranking, discriminacion, leer_serie, alinear

EVAL = [201908, 201909, 201910]
HIST = [201905, 201906, *EVAL]
FRACCIONES = [.02, .03, .04, .05]


def plan(cfg, hasta):
    h = cfg['hpo']
    c = cfg['calendario']
    folds = [(f['validar'], f['entrenar'], f['validar'], 'desarrollo') for f in h['folds']]
    if [f[0] for f in folds] != HIST[:2] or h['origen'] != 201908:
        raise ValueError('Los folds de desarrollo deben coincidir con el baseline')
    if (c['ventana_desde'], c['ventana_hasta'], c['origen_listas_produccion']) != (7, 2, 201908):
        raise ValueError('La ventana y origen de listas deben coincidir con el baseline')
    folds += [(m, cal.ventana_entrenamiento(m), c['origen_listas_produccion'], 'produccion')
              for m in EVAL if m <= hasta]
    if any(not cal.target_maduro(t, m) for m, ts, _, _ in folds for t in ts):
        raise ValueError('Fold con target inmaduro')
    return folds


def validar_fuentes(cfg, fuentes, folds):
    """La configuración debe reproducir la procedencia de los v3/v4 guardados."""
    if cfg['features'].get('rezago_rotura_por_cliente', False):
        raise ValueError('Usar la configuración original sin recuperación por cliente')
    if len(P.semillas(cfg)) != 1:
        raise ValueError('El baseline experimental utiliza una sola semilla')
    elecciones = {}
    for nombre, estado in fuentes.items():
        for variante in ('v3', 'v4'):
            e = P.elegido(estado, variante, 201908)
            elecciones[nombre, variante] = e
            for m, train, origen, tipo in folds:
                meta = json.loads((estado.raiz/'scores'/variante/f'{m}.json').read_text())
                esperado = P._procedencia(cfg, variante, e, train, origen, m, tipo)
                for k in ('modelo', 'mes', 'tipo', 'meses_entrenamiento', 'origen_lista', 'huella'):
                    if meta[k] != esperado[k]:
                        raise ValueError(f'Configuración/procedencia distinta: {nombre}/{variante}/{m}: {k}')
                if not estado.existe('scores', m, variante):
                    raise FileNotFoundError(f'Falta score {nombre}/{variante}/{m}')
    if any(elecciones[n, 'v3']['opcion_baja1'] != 'positivo_0.5' for n in fuentes):
        raise ValueError('El tratamiento BAJA+1 de v3 debe coincidir con el baseline')
    origen_estado = fuentes['original']
    for m, train, origen, _ in folds:
        for t in [*train, m]:
            sub = features.carpeta(cfg, 'v3', origen)
            if not origen_estado.existe('features', t, sub):
                raise FileNotFoundError(f'Falta matriz v3 original: {origen_estado.ruta("features", t, sub)}. '
                                        'Verificá que config/experimental.toml sea la de la corrida original.')
        for t in train:
            if not origen_estado.vista(m).existe('etiquetas', t):
                raise FileNotFoundError(f'Falta etiqueta madura {t} en {m}')
    return elecciones


def matriz_v5(fuente, destino, cfg, cache, meses, origen, decision, con_target, opcion='negativo'):
    col_id, col_mes = cfg['columnas']['id'], cfg['columnas']['mes']
    sub = features.carpeta(cfg, 'v3', origen)
    if origen > decision or any(m > decision for m in meses):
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
        if not lon.index.is_unique or len(base) != len(lon) or not base.index.isin(lon.index).all():
            raise ValueError(f'Clientes distintos entre matrices en {m}')
        lon = lon.reindex(base.index)
        nombres_base = [v for v in base if v != col_mes]
        # No reintroducir una variable descartada por v3 en este origen.
        nombres_lon = [v for v in lon if v.startswith('long6_meses_') or
                       (v.startswith('long6__') and v.split('__')[1] in nombres_base)]
        nombres = nombres_base + nombres_lon
        if len(nombres) != len(set(nombres)) or len(nombres_lon) <= 2:
            raise ValueError('Columnas longitudinales vacías o duplicadas')
        if X is None:
            nombres_ref = nombres
            X = np.empty((n_total, len(nombres)), np.float32)
        elif nombres != nombres_ref:
            raise ValueError('Esquema distinto entre meses del fold')
        ids = base.index.to_numpy()
        if con_target:
            et = vista.etiquetas(m).set_index(col_id)
            if not et.index.is_unique or len(et) != len(base) or not base.index.isin(et.index).all():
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


def evaluar(cfg, fuentes, destino, hasta, salida):
    meses_eval = [m for m in EVAL if m <= hasta]
    hist = HIST[:2] + meses_eval
    componentes = {f'{v}_{n}': (estado, v) for n, estado in fuentes.items() for v in ('v3', 'v4')}
    componentes |= {f'v5_{n}': (destino, f'v5_{n}') for n in fuentes}
    candidatos = {k: [k] for k in componentes}
    candidatos |= {'A_original': ['v3_original', 'v4_original'],
                   'D_mixto': ['v3_alternativo', 'v4_original']}
    for n in fuentes:
        candidatos[f'v5_{n}_mas_v4orig'] = [f'v5_{n}', 'v4_original']
        candidatos[f'A_mas_v5_{n}'] = [*candidatos['A_original'], f'v5_{n}']
        candidatos[f'D_mas_v5_{n}'] = [*candidatos['D_mixto'], f'v5_{n}']
    id_col = cfg['columnas']['id']
    acierto, error = cfg['ganancia']['acierto'], cfg['ganancia']['error']
    curvas, tps, met, corr = {}, {}, {}, []
    for m in hist:
        etiquetas = fuentes['original'].vista(201912).etiquetas(m).set_index(id_col)['clase_ternaria']
        if not etiquetas.index.is_unique or not etiquetas.isin(['CONTINUA','BAJA+1','BAJA+2']).all():
            raise ValueError(f'Etiquetas inválidas {m}')
        partes = {k: leer_serie(e.ruta('scores', m, v), id_col, 'score') for k, (e, v) in componentes.items()}
        scores = {}
        for k, cs in candidatos.items():
            s = partes[cs[0]]
            if len(cs) > 1:
                s = sum((alinear(partes[v], s.index, k) for v in cs)) / len(cs)
            if k == 'A_original':
                guardado = leer_serie(fuentes['original'].ruta('scores', m, 'promedio'), id_col, 'score')
                if not np.allclose(alinear(s, guardado.index, k), guardado, rtol=0, atol=1e-12):
                    raise ValueError('El promedio original no coincide')
                s = guardado
            scores[k] = s
            y, score, tp, g = ranking(s, etiquetas, acierto, error)
            curvas[k, m], tps[k, m] = g, tp
            if m in meses_eval:
                met[k, m] = discriminacion(y, score)
        if m in meses_eval:
            c = pd.DataFrame({k: alinear(s, etiquetas.index, k) for k,s in scores.items()}).rank().corr()
            for i, a in enumerate(c.columns):
                for b in c.columns[i+1:]:
                    corr.append(dict(mes=m, modelo_a=a, modelo_b=b, spearman=c.loc[a,b]))
    grid = P.grilla(cfg)
    r = cfg['respaldo']
    filas, curvas_csv = [], []
    for k in candidatos:
        for m in meses_eval:
            g, tp = curvas[k,m], tps[k,m]
            n, positivos = len(g)-1, tp[-1]
            prev = [t for t in hist if cal.target_maduro(t, m)][-r['meses']:]
            total = np.zeros(len(grid))
            for t in prev:
                gt = curvas[k,t]
                total += gt[np.clip(np.round(grid*(len(gt)-1)).astype(int), 1, len(gt)-1)]
            w = r['suavizado_puntos']
            frac = float(grid[np.argmax(np.convolve(total, np.ones(w)/w, mode='same'))])
            q = round(frac*n)
            auc, ap = met[k,m]
            fila = dict(modelo=k, mes=m, clientes=n, baja2=positivos, auc=auc, average_precision=ap,
                        meses_referencia=','.join(map(str, prev)), fraccion_historica=frac, envios=q,
                        aciertos=tp[q], precision=tp[q]/q, recall=tp[q]/positivos,
                        ganancia_historica=g[q], ganancia_max_retro=g.max(), envios_max_retro=g.argmax())
            for f in FRACCIONES:
                qf = round(f*n)
                fila[f'ganancia_{int(f*100)}pct'] = g[qf]
            filas.append(fila)
            for f in np.r_[0, grid]:
                qf=round(f*n)
                curvas_csv.append(dict(modelo=k,mes=m,fraccion=f,envios=qf,ganancia=g[qf]))
    df = pd.DataFrame(filas)
    original = pd.read_csv(fuentes['original'].raiz/'reporte'/'ganancias.csv').set_index('mes').loc[meses_eval]
    a = df[df.modelo.eq('A_original')].set_index('mes').loc[meses_eval]
    for x,z in [('envios','envios'),('aciertos','aciertos'),('ganancia_historica','ganancia'),('ganancia_max_retro','ganancia_max_retro')]:
        if not np.allclose(a[x],original[z],rtol=0,atol=.001):
            raise ValueError(f'Baseline A no reproducido: {x}')
    agg = {c:'sum' for c in ['envios','aciertos','ganancia_historica','ganancia_max_retro',*[f'ganancia_{int(f*100)}pct' for f in FRACCIONES]]}
    agg |= {'auc':'mean','average_precision':'mean'}
    resumen = df.groupby('modelo').agg(agg).sort_values('ganancia_historica',ascending=False)
    resumen['precision_global'] = resumen.aciertos/resumen.envios
    resumen['recall_global'] = resumen.aciertos/a.baja2.sum()
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida/'detalle_mensual.csv',index=False)
    resumen.to_csv(salida/'resumen.csv')
    pd.DataFrame(corr).to_csv(salida/'correlaciones.csv',index=False)
    pd.DataFrame(curvas_csv).to_csv(salida/'curvas_ganancia.csv',index=False)
    print('Baseline A reproducido exactamente. Ganancias en millones:')
    print((resumen[['ganancia_historica','ganancia_max_retro','ganancia_3pct']]/1e6).round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('config/experimental.toml'))
    p.add_argument('--longitudinal', type=Path, default=Path('config/longitudinal.toml'))
    p.add_argument('--original', type=Path, default=Path('../experimentos/00_original/estado'))
    p.add_argument('--alternativo', type=Path, default=Path('../experimentos/01_alternativo/estado'))
    p.add_argument('--destino', type=Path, default=Path('../experimentos/02_longitudinal/estado'))
    p.add_argument('--hasta', type=int, choices=EVAL, default=201910)
    p.add_argument('--hilos', type=int, default=6)
    p.add_argument('--verificar', action='store_true')
    args = p.parse_args()
    cfg = cargar(args.config)
    with args.longitudinal.open('rb') as f:
        spec = tomllib.load(f)
    rutas = [args.original.resolve(), args.alternativo.resolve(), args.destino.resolve()]
    if any(a == b or a in b.parents or b in a.parents for i,a in enumerate(rutas) for b in rutas[i+1:]):
        raise ValueError('Los tres estados deben estar separados')
    if not all((r/'esquema'/'esquema.json').is_file() for r in rutas[:2]):
        raise FileNotFoundError('No se encuentran los estados originales')
    fuentes = {'original': Estado(rutas[0]), 'alternativo': Estado(rutas[1])}
    fuente = fuentes['original']
    folds = plan(cfg, args.hasta)
    elecciones = validar_fuentes(cfg, fuentes, folds)
    seleccion, ausentes = L.seleccionar(leer_esquema(fuente), spec)
    print('Variables longitudinales:', json.dumps(seleccion, ensure_ascii=False))
    print('Nombres no presentes en esquema:', ausentes)
    print('Folds:', folds)
    sub = features.carpeta(cfg, 'v3', cfg['calendario']['origen_listas_produccion'])
    meta_lista = json.loads((fuente.raiz/'features'/sub/'lista_descarte.json').read_text())
    efectivas = [v for f in L.FAMILIAS for v in seleccion[f] if v not in meta_lista['descartadas']]
    print(f'Variables longitudinales efectivas en origen 201908 ({len(efectivas)}):', efectivas)
    if not efectivas:
        raise ValueError('Todas las variables longitudinales fueron descartadas en el origen')
    meses = sorted({t for m,ts,_,_ in folds for t in [m,*ts]})
    for m in meses:
        for t in cal.rango(max(cfg['calendario']['primer_mes'], cal.sumar(m,-5)), m):
            if not fuente.vista(m).existe('tratado',t) or not fuente.vista(m).existe('diagnostico',t):
                raise FileNotFoundError(f'Falta tratado/diagnóstico de {t}')
    if args.verificar:
        print('Configuración, scores y matrices v3 verificados. No se entrenó.')
        return
    destino = Estado(rutas[2])
    # No mezclar estados de otras configuraciones o fuentes.
    firma = huella(L.VERSION, cfg['features'], cfg['roturas'], cfg['columnas'], cfg['lgbm_fijos'],
                  cfg['calendario'], cfg['produccion'], cfg['hpo'], spec, seleccion,
                  {n: elecciones[n,'v3'] for n in fuentes}, list(map(str,rutas[:2])))
    manifiesto = destino.raiz/'v5_manifiesto.json'
    if manifiesto.exists() and json.loads(manifiesto.read_text())['huella'] != firma:
        raise ValueError('Destino v5 incompatible; elegí otro --destino')
    if not manifiesto.exists():
        if (destino.raiz/'scores').exists() or (destino.raiz/'longitudinal').exists():
            raise ValueError('Destino contiene artefactos sin manifiesto v5; elegí otro --destino')
        manifiesto.write_text(json.dumps(dict(huella=firma, seleccion=seleccion, ausentes=ausentes,
                                              spec=spec, fuentes=list(map(str,rutas[:2]))),indent=2))
    for m in meses:
        if not destino.existe('longitudinal',m,firma):
            t0=time.perf_counter()
            lon=L.construir(fuente,cfg,m,seleccion)
            destino.escribir_una_vez(lon,'longitudinal',m,firma)
            print(f'Features {m}: {len(lon)} filas, {len(lon.columns)-2} nuevas columnas; {time.perf_counter()-t0:.1f} s',flush=True)
            del lon
    for m,train,origen,tipo in folds:
        pendientes = []
        for n in fuentes:
            modelo=f'v5_{n}'
            e=elecciones[n,'v3']
            meta=P._procedencia(cfg,modelo,e,train,origen,m,tipo)
            meta |= {'huella':huella(meta['huella'],firma,modelo), 'longitudinal':firma,
                     'hiperparametros_base_disponibles_desde':e['disponible_desde'],
                     'definicion_experimental_hasta':201912,
                     'uso':'desarrollo retrospectivo; no stacking de producción'}
            if not P._ya_hecho(destino,modelo,m,meta):
                if destino.existe('scores',m,modelo) or P._ruta_meta(destino,modelo,m).exists():
                    raise ValueError(f'Score parcial {modelo}/{m}; revisar antes de continuar')
                pendientes.append((modelo,e,meta))
        if not pendientes:
            print(f'{m}: scores reutilizados',flush=True); continue
        t0=time.perf_counter()
        X,y,w,_,nombres=matriz_v5(fuente,destino,cfg,firma,train,origen,m,True,'positivo_0.5')
        Xt,_,_,ids,nombres_t=matriz_v5(fuente,destino,cfg,firma,[m],origen,m,False)
        if nombres != nombres_t:
            raise ValueError('Esquemas train/test diferentes')
        print(f'{m}: train {X.shape}; test {Xt.shape}; matrices {time.perf_counter()-t0:.1f}s',flush=True)
        for modelo,e,meta in pendientes:
            score,seg=P._entrenar_y_puntuar(cfg,e,X,y,w,Xt,args.hilos)
            if not np.isfinite(score).all():
                raise ValueError('Scores no finitos')
            meta |= dict(filas_entrenamiento=len(y),filas_puntuadas=len(ids),segundos=seg,n_features=len(nombres),
                         features_longitudinales=[v for v in nombres if v.startswith('long6_')])
            P._guardar(destino,cfg,modelo,m,ids,score,meta)
            print(f'{m} {modelo}: {seg}',flush=True)
        del X,Xt,y,w,ids
    evaluar(cfg,fuentes,destino,args.hasta,destino.raiz/'comparacion'/str(args.hasta))


if __name__ == '__main__':
    main()
