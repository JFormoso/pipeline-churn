#!/usr/bin/env python3
"""Comparación retrospectiva de desarrollo (solo 2019). No entrena ni modifica estados."""
import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HIST = (201905, 201906, 201908, 201909, 201910)
EVAL = (201908, 201909, 201910)
FRACCIONES = (0.02, 0.03, 0.04, 0.05)
COMPONENTES = {
    'v3_original': ('original', 'v3'), 'v4_original': ('original', 'v4'),
    'v3_alternativo': ('alternativo', 'v3'), 'v4_alternativo': ('alternativo', 'v4'),
}
CANDIDATOS = {k: (k,) for k in COMPONENTES} | {
    'A_original': ('v3_original', 'v4_original'),
    'B_alternativo': ('v3_alternativo', 'v4_alternativo'),
    'C_v3orig_v4alt': ('v3_original', 'v4_alternativo'),
    'D_v3alt_v4orig': ('v3_alternativo', 'v4_original'),
}


def indice(m):
    return (m // 100) * 12 + m % 100 - 1


def leer_serie(ruta, id_col, valor):
    df = pd.read_parquet(ruta, columns=[id_col, valor])
    if df[id_col].isna().any() or df[id_col].duplicated().any():
        raise ValueError(f'IDs nulos o duplicados: {ruta}')
    s = df.set_index(id_col)[valor]
    if s.isna().any():
        raise ValueError(f'Valores faltantes: {ruta}')
    return s


def alinear(s, referencia, contexto):
    if len(s) != len(referencia) or not referencia.isin(s.index).all():
        raise ValueError(f'Poblaciones diferentes: {contexto}')
    return s.reindex(referencia)


def ranking(s, etiquetas, acierto, error):
    y = (alinear(etiquetas, s.index, 'etiquetas') == 'BAJA+2').to_numpy(np.int8)
    score = s.to_numpy(dtype=float)
    if not np.isfinite(score).all():
        raise ValueError('Score no finito')
    orden = np.argsort(-score, kind='stable')
    ys = y[orden]
    tp = np.r_[0, np.cumsum(ys, dtype=np.int64)]
    k = np.arange(len(y) + 1)
    gan = tp * acierto + (k - tp) * error
    return y, score, tp, gan


def discriminacion(y, score):
    # ROC AUC con rangos medios para empates; AP no interpolada, agrupando empates.
    p = int(y.sum())
    n = len(y) - p
    if not p or not n:
        raise ValueError('Se necesitan ambas clases para AUC y AP')
    rangos = pd.Series(score).rank(method='average').to_numpy()
    auc = (rangos[y == 1].sum() - p * (p + 1) / 2) / (p * n)
    o = np.argsort(-score, kind='stable')
    so, yo = score[o], y[o]
    fin = np.r_[np.flatnonzero(so[1:] != so[:-1]), len(so) - 1]
    t = np.cumsum(yo)[fin]
    ap = np.sum(np.diff(np.r_[0, t]) / p * t / (fin + 1))
    return float(auc), float(ap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', type=Path, default=Path('../experimentos/00_original/estado'))
    p.add_argument('--alternativo', type=Path, default=Path('../experimentos/01_alternativo/estado'))
    p.add_argument('--config', type=Path, default=Path('config/experimental.toml'))
    p.add_argument('--salida', type=Path, default=Path('../experimentos/comparacion_scores_2019'))
    args = p.parse_args()
    if args.salida.exists():
        raise FileExistsError(f'{args.salida} ya existe. Usá --salida con otro nombre.')
    with args.config.open('rb') as f:
        cfg = tomllib.load(f)
    id_col = cfg['columnas']['id']
    acierto, error = cfg['ganancia']['acierto'], cfg['ganancia']['error']
    r = cfg['respaldo']
    # Misma grilla y suavizado que el pipeline, para reproducir el baseline.
    grilla = np.arange(r['paso'], r['max_fraccion'] + r['paso']/2, r['paso'])
    estados = {'original': args.original, 'alternativo': args.alternativo}
    curvas, tps, met, corr, curvas_export = {}, {}, {}, [], []
    detalle = []
    for mes in HIST:
        et = {}
        for nombre, estado in estados.items():
            ruta = estado / 'etiquetas' / f'{mes}.parquet'
            et[nombre] = leer_serie(ruta, id_col, 'clase_ternaria')
            mad = pd.read_parquet(ruta, columns=['madura_en'])['madura_en']
            if mad.isna().any() or not mad.map(lambda x: indice(int(x)) == indice(mes)+2).all():
                raise ValueError(f'Madurez incorrecta: {ruta}')
        etiquetas = et['original']
        if not etiquetas.isin(['BAJA+1','BAJA+2','CONTINUA']).all():
            raise ValueError(f'Clase desconocida en {mes}')
        if not alinear(et['alternativo'], etiquetas.index, mes).eq(etiquetas).all():
            raise ValueError(f'Etiquetas diferentes entre experimentos en {mes}')
        partes = {}
        semillas = []
        for nombre, (experimento, modelo) in COMPONENTES.items():
            base = estados[experimento] / 'scores' / modelo / str(mes)
            meta = json.loads(base.with_suffix('.json').read_text())
            tipo = 'produccion' if mes in EVAL else 'desarrollo'
            if meta['tipo'] != tipo or meta['mes'] != mes or meta['modelo'] != modelo:
                raise ValueError(f'Procedencia inesperada: {base}')
            if any(indice(m) > indice(mes)-2 for m in meta['meses_entrenamiento']):
                raise ValueError(f'Ventana temporal incorrecta: {base}')
            semillas.append(tuple(meta['semillas']))
            partes[nombre] = leer_serie(base.with_suffix('.parquet'), id_col, 'score')
            alinear(partes[nombre], etiquetas.index, base)
        if len(set(semillas)) != 1:
            raise ValueError(f'Semillas diferentes entre modelos en {mes}')
        scores = {}
        for nombre, componentes in CANDIDATOS.items():
            s = partes[componentes[0]]
            if len(componentes) == 2:
                s = (s + alinear(partes[componentes[1]], s.index, nombre)) / 2
            # Comprobar los promedios A/B y respetar su orden original ante empates.
            if nombre in ('A_original', 'B_alternativo'):
                estado = estados['original' if nombre == 'A_original' else 'alternativo']
                guardado = leer_serie(estado/'scores'/'promedio'/f'{mes}.parquet', id_col, 'score')
                if not np.allclose(alinear(s, guardado.index, nombre), guardado, rtol=0, atol=1e-12):
                    raise ValueError(f'Promedio guardado no coincide: {nombre}, {mes}')
                s = guardado
            scores[nombre] = s
            y, score, tp, gan = ranking(s, etiquetas, acierto, error)
            curvas[nombre, mes], tps[nombre, mes] = gan, tp
            if mes in EVAL:
                met[nombre, mes] = discriminacion(y, score)
        if mes in EVAL:
            frame = pd.DataFrame({k: alinear(v, etiquetas.index, k) for k, v in scores.items()})
            c = frame.rank().corr()  # Spearman, sin dependencia de scipy
            for i, a in enumerate(c.columns):
                for b in c.columns[i+1:]:
                    corr.append({'mes': mes, 'modelo_a': a, 'modelo_b': b, 'spearman': c.loc[a,b]})
        print(f'{mes}: {len(etiquetas):,} clientes; 8 rankings verificados', flush=True)

    for nombre in CANDIDATOS:
        for mes in EVAL:
            gan, tp = curvas[nombre, mes], tps[nombre, mes]
            n, positivos = len(gan)-1, int(tp[-1])
            auc, ap = met[nombre, mes]
            # Solo se consulta el target de meses maduros en el origen de decisión.
            prev = [j for j in HIST if indice(j)+2 <= indice(mes)][-r['meses']:]
            total = np.zeros(len(grilla))
            for j in prev:
                g = curvas[nombre, j]
                ks = np.clip(np.round(grilla*(len(g)-1)).astype(int), 1, len(g)-1)
                total += g[ks]
            w = r['suavizado_puntos']
            fr = float(grilla[np.argmax(np.convolve(total, np.ones(w)/w, mode='same'))])
            k = round(fr*n)
            fila = dict(modelo=nombre, mes=mes, clientes=n, baja2=positivos, auc=auc, average_precision=ap,
                        fraccion_historica=fr, meses_referencia=','.join(map(str, prev)), envios=k,
                        aciertos=int(tp[k]), precision=tp[k]/k if k else np.nan,
                        recall=tp[k]/positivos, ganancia_historica=gan[k],
                        ganancia_max_retro=gan.max(), envios_max_retro=int(gan.argmax()))
            for f in FRACCIONES:
                q = round(f*n)
                tag = f'{f*100:.0f}pct'
                fila[f'ganancia_{tag}'] = gan[q]
                fila[f'precision_{tag}'] = tp[q]/q
                fila[f'recall_{tag}'] = tp[q]/positivos
            detalle.append(fila)
            for f in np.r_[0, grilla]:
                q = round(f*n)
                curvas_export.append(dict(modelo=nombre, mes=mes, fraccion=f, envios=q, ganancia=gan[q]))
    df = pd.DataFrame(detalle)
    # Validación independiente contra los reportes ya generados.
    for nombre, estado in [('A_original', args.original), ('B_alternativo', args.alternativo)]:
        esperado = pd.read_csv(estado/'reporte'/'ganancias.csv').set_index('mes').loc[list(EVAL)]
        nuevo = df[df.modelo.eq(nombre)].set_index('mes').loc[list(EVAL)]
        for x, z in [('envios','envios'), ('aciertos','aciertos'), ('ganancia_historica','ganancia'),
                     ('ganancia_max_retro','ganancia_max_retro'), ('envios_max_retro','envios_max_retro')]:
            if not np.allclose(nuevo[x], esperado[z], rtol=0, atol=0.001):
                raise ValueError(f'No se reproduce {nombre}: {x}. Revisar antes de comparar.')
    agreg = {c:'sum' for c in ['envios','aciertos','ganancia_historica','ganancia_max_retro',
                              *[f'ganancia_{f*100:.0f}pct' for f in FRACCIONES]]}
    agreg.update({'auc':'mean', 'average_precision':'mean'})
    resumen = df.groupby('modelo', sort=False).agg(agreg).rename(columns={'auc':'auc_medio','average_precision':'ap_media'})
    resumen['precision_global'] = resumen.aciertos / resumen.envios
    resumen['recall_global'] = resumen.aciertos / df[df.modelo.eq('A_original')].baja2.sum()
    resumen = resumen.sort_values('ganancia_historica', ascending=False)
    args.salida.mkdir(parents=True, exist_ok=False)
    df.to_csv(args.salida/'detalle_mensual.csv', index=False)
    resumen.to_csv(args.salida/'resumen.csv')
    pd.DataFrame(corr).to_csv(args.salida/'correlaciones.csv', index=False)
    pd.DataFrame(curvas_export).to_csv(args.salida/'curvas_ganancia.csv', index=False)
    print('\nBaselines A y B reproducidos exactamente.\n')
    mostrar = resumen[['ganancia_historica','ganancia_max_retro','ganancia_4pct','auc_medio','ap_media']].copy()
    for col in mostrar.columns[:3]:
        mostrar[col] = mostrar[col].astype(float) / 1e6
    print(mostrar.round(4).to_string())
    print(f'\nGanancias en millones en pantalla; CSV en pesos. Archivos: {args.salida}')


if __name__ == '__main__':
    main()
