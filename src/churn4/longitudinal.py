"""Estadísticas de historia calendario, exclusivamente de datos tratados, sin arrastre.
Las correcciones de escala se aceptan; los NA por rotura no son actividad cero.
Cada columna se calcula en float64 y se almacena en float32.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import calendario as cal

VERSION = 1
FAMILIAS = ('montos', 'cantidades', 'indicadores')


def seleccionar(esquema, spec):
    if spec['ventana'] != 6:
        raise ValueError('Esta versión experimental utiliza seis meses calendario')
    pedido = [v for f in FAMILIAS for v in spec[f]]
    if len(set(pedido)) != len(pedido):
        raise ValueError('Variables longitudinales repetidas')
    if set(pedido) & {'numero_de_cliente', 'foto_mes', 'clase_ternaria', 'madura_en'}:
        raise ValueError('Variable no permitida')
    disponibles = {f: [v for v in spec[f] if v in esquema] for f in FAMILIAS}
    if not any(disponibles.values()):
        raise ValueError('Ninguna variable longitudinal está en el esquema')
    return disponibles, [v for v in pedido if v not in esquema]


def estadisticas(x, presente, anulada, familia):
    """x: filas clientes, columnas meses ordenados (antiguo -> actual).
    presente y anulada: máscaras de igual forma. No se cruzan huecos para transiciones.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    x[~presente | anulada | ~np.isfinite(x)] = np.nan
    ok = np.isfinite(x)
    n = ok.sum(1)
    def dividir(a, b):
        return np.divide(a, b, out=np.full(len(x), np.nan), where=b > 0)
    suma = np.nansum(x, axis=1)
    media = dividir(suma, n)
    out = {'n_validos': n, 'n_anulados': (presente & anulada).sum(1),
           'n_na_no_anulado': (presente & ~anulada & ~ok).sum(1),
           'actual_obs': x[:, -1]}
    if familia != 'indicadores':
        t = np.arange(x.shape[1], dtype=float)
        tm = dividir((ok * t).sum(1), n)
        dt = np.where(ok, t - tm[:, None], 0.)
        dx = np.where(ok, x - media[:, None], 0.)
        out.update(media=media, pendiente=dividir((dt * dx).sum(1), (dt**2).sum(1)),
                   sd=np.sqrt(dividir((dx**2).sum(1), n - 1)),
                   actual_menos_media=x[:, -1] - media)
        if familia == 'montos':
            out['min'] = np.where(n > 0, np.where(ok, x, np.inf).min(1), np.nan)
            out['max'] = np.where(n > 0, np.where(ok, x, -np.inf).max(1), np.nan)
    if familia != 'montos':
        activo = ok & (x > 0)
        nact = activo.sum(1)
        out['n_activos'] = np.where(n > 0, nact, np.nan)
        out['frac_activos'] = dividir(nact, n)
        edad = np.where(activo, np.arange(x.shape[1]-1, -1, -1), np.inf).min(1)
        out['meses_ultima_actividad_obs'] = np.where(nact > 0, edad, np.nan)
        if familia == 'indicadores':
            pares = ok[:, 1:] & ok[:, :-1]
            out['n_pares_validos'] = pares.sum(1)
            out['transiciones'] = np.where(pares.any(1), (pares & (activo[:, 1:] != activo[:, :-1])).sum(1), np.nan)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def construir(estado, cfg, mes, seleccion):
    """Una fila por cliente del mes actual. Lee solo t..t-5, por ID.
    `ceros_a_na`: diferencia ceros anulados de NA originales usando crudo.
    `na_mes`: marca toda observación presente como anulada. No usa _mes_para_rezago.
    """
    col_id, col_mes = cfg['columnas']['id'], cfg['columnas']['mes']
    vista = estado.vista(mes)
    variables = [v for f in FAMILIAS for v in seleccion[f]]
    actual = vista.leer('tratado', mes, columnas=[col_id]).set_index(col_id).index
    if not actual.is_unique or actual.hasnans:
        raise ValueError(f'IDs inválidos en {mes}')
    meses = [cal.sumar(mes, -i) for i in range(5, -1, -1)]
    n = len(actual)
    valores = np.full((len(variables), n, 6), np.nan, dtype=np.float64)
    anuladas = np.zeros((len(variables), n, 6), dtype=bool)
    presente = np.zeros((n, 6), dtype=bool)
    disponibles = 0
    for i, t in enumerate(meses):
        if not vista.existe('tratado', t):
            if t >= cfg['calendario']['primer_mes']:
                raise FileNotFoundError(f'Falta tratado de {t}, requerido por {mes}')
            continue
        disponibles += 1
        d = vista.leer('tratado', t, columnas=[col_id, *variables]).set_index(col_id)
        if not d.index.is_unique or d.index.hasnans:
            raise ValueError(f'IDs inválidos en {t}')
        presente[:, i] = actual.isin(d.index)
        valores[:, :, i] = d.reindex(actual).to_numpy(dtype=np.float64).T
        diag = vista.leer('diagnostico', t, columnas=['variable', 'tratamiento']).set_index('variable')['tratamiento']
        if not set(variables).issubset(diag.index):
            raise ValueError(f'Diagnóstico incompleto en {t}')
        ceros = [v for v in variables if diag[v] == 'ceros_a_na']
        raw = (vista.leer('crudo', t, columnas=[col_id, *ceros]).set_index(col_id).reindex(actual)
               if ceros else None)
        for j, v in enumerate(variables):
            if diag[v] == 'na_mes':
                anuladas[j, :, i] = presente[:, i]
            elif diag[v] == 'ceros_a_na':
                anuladas[j, :, i] = raw[v].eq(0).to_numpy() & presente[:, i]
    cols = {col_id: actual.to_numpy(), col_mes: np.full(n, mes, np.int32),
            'long6_meses_disponibles': np.full(n, disponibles, np.float32),
            'long6_meses_cliente': presente.sum(1).astype(np.float32)}
    j = 0
    for f in FAMILIAS:
        for v in seleccion[f]:
            for k, a in estadisticas(valores[j], presente, anuladas[j], f).items():
                cols[f'long6__{v}__{k}'] = a
            j += 1
    return pd.DataFrame(cols)
