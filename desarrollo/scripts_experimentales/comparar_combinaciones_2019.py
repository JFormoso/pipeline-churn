#!/usr/bin/env python3
"""Comparación de promedios simples y de percentiles. Desarrollo 2019, solo lectura.
Ejecutar desde la raíz del repositorio churn-pipeline-v4.
"""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from comparar_scores_2019 import alinear, discriminacion, indice, leer_serie, ranking

HIST = (201905, 201906, 201908, 201909, 201910)
EVAL = HIST[2:]
# Mantener orden y nombres del experimento v6, incluso para desempates.
ENSAMBLES = {
    'A_original': ('v3_original', 'v4_original'),
    'A_mas_v5_original': ('v3_original', 'v4_original', 'v5_original'),
    'v6b_mas_v4orig_v5orig': ('v6b', 'v4_original', 'v5_original'),
    'v6b_mas_v5orig': ('v6b', 'v5_original'),
}
FRACCIONES = (0.001, 0.005, 0.01, 0.02, 0.025, 0.03, 0.04, 0.05)
METODOS = ('simple', 'percentiles')


def tag(f):
    return f'ganancia_top_{100*f:g}'.replace('.', '_') + 'pct'


def combinar(partes, componentes, metodo):
    ref = partes[componentes[0]].index
    ss = [alinear(partes[k], ref, k) for k in componentes]
    if metodo == 'percentiles':
        # Rank medio ante empates, de menor a mayor riesgo. No utiliza etiquetas.
        ss = [s.rank(method='average', pct=True) for s in ss]
    elif metodo != 'simple':
        raise ValueError(f'Método desconocido: {metodo}')
    return sum(ss) / len(ss)


def leer_mes(raices, mes, id_col):
    original, v5, v6 = raices
    ruta = original / 'etiquetas' / f'{mes}.parquet'
    et = leer_serie(ruta, id_col, 'clase_ternaria')
    mad = pd.read_parquet(ruta, columns=['madura_en'])['madura_en']
    if mad.isna().any() or not mad.map(lambda x: indice(int(x)) == indice(mes)+2).all():
        raise ValueError(f'Madurez incorrecta: {ruta}')
    if not et.isin(['CONTINUA', 'BAJA+1', 'BAJA+2']).all():
        raise ValueError(f'Clases inválidas: {ruta}')
    partes, semillas = {}, set()
    for nombre, raiz, modelo in [('v3_original', original, 'v3'), ('v4_original', original, 'v4'),
                                 ('v5_original', v5, 'v5_original'), ('v6b', v6, 'v6b')]:
        base = raiz / 'scores' / modelo / str(mes)
        meta = json.loads(base.with_suffix('.json').read_text())
        tipo = 'produccion' if mes in EVAL else 'desarrollo'
        if (meta['modelo'], meta['mes'], meta['tipo']) != (modelo, mes, tipo):
            raise ValueError(f'Procedencia incorrecta: {base}')
        train = meta['meses_entrenamiento']
        offsets = [indice(mes)-indice(t) for t in train]
        esperado = list(range(4 if modelo == 'v6b' or mes == 201905 else 5 if mes == 201906 else 7, 1, -1))
        if offsets != esperado:
            raise ValueError(f'Ventana incorrecta: {base}: {train}')
        semillas.add(tuple(meta['semillas']))
        s = leer_serie(base.with_suffix('.parquet'), id_col, 'score')
        alinear(s, et.index, base)
        if not np.isfinite(s.to_numpy(dtype=float)).all():
            raise ValueError(f'Scores no finitos: {base}')
        partes[nombre] = s
    if len(semillas) != 1 or len(next(iter(semillas))) != 1:
        raise ValueError(f'Semillas no comparables en {mes}: {semillas}')
    guardado = leer_serie(original/'scores'/'promedio'/f'{mes}.parquet', id_col, 'score')
    reconstruido = combinar(partes, ENSAMBLES['A_original'], 'simple')
    if not np.allclose(alinear(reconstruido, guardado.index, 'A'), guardado, rtol=0, atol=1e-12):
        raise ValueError(f'Promedio A no coincide: {mes}')
    return et, partes, guardado


def fraccion(curvas, nombre, metodo, mes, grid, r):
    prev = [j for j in HIST if indice(j)+2 <= indice(mes)][-r['meses']:]
    if not prev:
        raise ValueError('Sin meses maduros de referencia')
    total = np.zeros(len(grid))
    for j in prev:
        g = curvas[nombre, metodo, j]
        q = np.clip(np.round(grid*(len(g)-1)).astype(int), 1, len(g)-1)
        total += g[q]
    w = r['suavizado_puntos']
    f = float(grid[np.argmax(np.convolve(total, np.ones(w)/w, mode='same'))])
    return f, prev


def calcular(cfg, cargar_mes):
    acierto, error = cfg['ganancia']['acierto'], cfg['ganancia']['error']
    r = cfg['respaldo']
    grid = np.arange(r['paso'], r['max_fraccion']+r['paso']/2, r['paso'])
    curvas, tps, met, corr = {}, {}, {}, []
    for mes in HIST:
        et, partes, guardado = cargar_mes(mes)
        for nombre, cs in ENSAMBLES.items():
            scores = {}
            for metodo in METODOS:
                s = combinar(partes, cs, metodo)
                if nombre == 'A_original':
                    # Mismo orden estable para ambos métodos en A.
                    s = guardado if metodo == 'simple' else alinear(s, guardado.index, nombre)
                y, score, tp, g = ranking(s, et, acierto, error)
                key = nombre, metodo, mes
                curvas[key], tps[key] = g, tp
                if mes in EVAL:
                    met[key] = discriminacion(y, score)
                scores[metodo] = s
            if mes in EVAL:
                x = scores['simple'].rank(method='average')
                z = alinear(scores['percentiles'], x.index, nombre).rank(method='average')
                corr.append(dict(modelo=nombre, mes=mes, spearman_simple_percentiles=x.corr(z)))
        print(f'{mes}: {len(et):,} clientes; 8 rankings calculados', flush=True)
    filas, export = [], []
    for nombre in ENSAMBLES:
        for mes in EVAL:
            f_simple, _ = fraccion(curvas, nombre, 'simple', mes, grid, r)
            for metodo in METODOS:
                g, tp = curvas[nombre, metodo, mes], tps[nombre, metodo, mes]
                n, p = len(g)-1, int(tp[-1])
                f, prev = fraccion(curvas, nombre, metodo, mes, grid, r)
                q, q_simple = round(f*n), round(f_simple*n)
                auc, ap = met[nombre, metodo, mes]
                row = dict(modelo=nombre, metodo=metodo, mes=mes, clientes=n, baja2=p,
                           auc=auc, average_precision=ap, meses_referencia=','.join(map(str,prev)),
                           fraccion_historica=f, envios=q, aciertos=int(tp[q]),
                           precision=tp[q]/q if q else np.nan, recall=tp[q]/p,
                           ganancia_historica=int(g[q]), ganancia_max_retro=int(g.max()),
                           envios_max_retro=int(g.argmax()), envios_politica_simple=q_simple,
                           ganancia_k_simple=int(g[q_simple]), aciertos_k_simple=int(tp[q_simple]))
                for f0 in FRACCIONES:
                    row[tag(f0)] = int(g[round(f0*n)])
                filas.append(row)
                for f0 in np.r_[0, grid]:
                    k = round(f0*n)
                    export.append(dict(modelo=nombre, metodo=metodo, mes=mes, fraccion=f0,
                                       envios=k, aciertos=int(tp[k]), ganancia=int(g[k])))
    df = pd.DataFrame(filas)
    sumar = ['envios','aciertos','ganancia_historica','ganancia_max_retro','envios_politica_simple',
             'ganancia_k_simple','aciertos_k_simple', *map(tag, FRACCIONES)]
    resumen = df.groupby(['modelo','metodo']).agg({**{c:'sum' for c in sumar}, 'auc':'mean','average_precision':'mean'})
    resumen['precision_global'] = resumen.aciertos/resumen.envios
    resumen['recall_global'] = resumen.aciertos/df[(df.modelo=='A_original') & (df.metodo=='simple')].baja2.sum()
    resumen = resumen.sort_values('ganancia_historica',ascending=False)
    return df, resumen, pd.DataFrame(corr), pd.DataFrame(export)


def validar_previo(df, previo):
    cols = ['clientes','baja2','auc','average_precision','fraccion_historica','envios','aciertos',
            'precision','recall','ganancia_historica','ganancia_max_retro','envios_max_retro']
    mapa = {**{c:c for c in cols}, **{f'ganancia_{i}pct':tag(i/100) for i in (2,3,4,5)}}
    nuevo = df[df.metodo.eq('simple')].set_index(['modelo','mes'])
    esperado = previo.set_index(['modelo','mes']).loc[nuevo.index]
    if not esperado.index.is_unique:
        raise ValueError('Filas duplicadas en reporte v6')
    for c,z in mapa.items():
        if not np.allclose(nuevo[z], esperado[c], rtol=0, atol=1e-6, equal_nan=True):
            dif = ~np.isclose(nuevo[z], esperado[c], rtol=0, atol=1e-6, equal_nan=True)
            raise ValueError(f'No se reproduce v6 ({c}): {list(nuevo.index[dif])}. No usar resultados.')
    if not nuevo['meses_referencia'].eq(esperado['meses_referencia']).all():
        raise ValueError('Meses de referencia distintos de v6')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config/experimental.toml'))
    p.add_argument('--original',type=Path,default=Path('../experimentos/00_original/estado'))
    p.add_argument('--v5',type=Path,default=Path('../experimentos/02_longitudinal/estado'))
    p.add_argument('--v6',type=Path,default=Path('../experimentos/03_ventana_corta/estado'))
    p.add_argument('--salida',type=Path,default=Path('../experimentos/comparacion_combinaciones_2019'))
    args=p.parse_args()
    raices = tuple(x.resolve() for x in (args.original,args.v5,args.v6))
    salida = args.salida.resolve()
    if salida.exists() or any(salida==r or r in salida.parents for r in raices):
        raise ValueError('Usar una carpeta de salida nueva, fuera de los estados originales')
    with args.config.open('rb') as f:
        cfg=tomllib.load(f)
    if cfg['features'].get('rezago_rotura_por_cliente',False):
        raise ValueError('Utilizar la configuración del baseline')
    previo = pd.read_csv(raices[2]/'comparacion'/'201910'/'detalle_mensual.csv')
    df,resumen,corr,curvas = calcular(cfg,lambda m: leer_mes(raices,m,cfg['columnas']['id']))
    validar_previo(df,previo)
    salida.mkdir(parents=True,exist_ok=False)
    df.to_csv(salida/'detalle_mensual.csv',index=False)
    resumen.to_csv(salida/'resumen.csv')
    corr.to_csv(salida/'correlaciones.csv',index=False)
    curvas.to_csv(salida/'curvas_ganancia.csv',index=False)
    (salida/'manifiesto.json').write_text(json.dumps(dict(ensambles=ENSAMBLES,metodos=METODOS,
        fuentes=list(map(str,raices)),meses=HIST,evaluacion=EVAL,referencia=cfg['respaldo'],
        desempates='estable, orden del primer modelo; A usa orden del promedio original',
        alcance='desarrollo retrospectivo 2019; no probabilidades calibradas ni scores de stacking productivo'),indent=2))
    print('Los cuatro promedios simples reproducen las métricas mensuales de v6.')
    mostrar = resumen[['ganancia_historica','ganancia_max_retro','ganancia_k_simple',tag(.02),tag(.025),tag(.03)]]/1e6
    print('\nGanancias en millones:'); print(mostrar.round(3).to_string())
    print(f'\nResultados en pesos: {salida}')


if __name__ == '__main__':
    main()
