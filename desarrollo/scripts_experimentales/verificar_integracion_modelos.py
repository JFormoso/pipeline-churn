#!/usr/bin/env python3
"""Replay 2019 de los modelos mensuales, con las matrices originales en solo lectura."""
import argparse
import json
from pathlib import Path
import numpy as np
from churn4.almacen import Estado
from churn4.config import cargar
from churn4 import modelos_extendidos as E, produccion as P


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='config/experimental.toml')
    p.add_argument('--mes', type=int, choices=[201908, 201909, 201910], default=201908)
    p.add_argument('--hilos', type=int, default=6)
    p.add_argument('--original', default='../experimentos/00_original/estado')
    p.add_argument('--v5', default='../experimentos/02_longitudinal/estado')
    p.add_argument('--v6', default='../experimentos/03_ventana_corta/estado')
    p.add_argument('--destino', default='../experimentos/06_integracion_modelos/estado')
    a = p.parse_args(); cfg = cargar(a.config)
    if len(P.semillas(cfg)) != 1:
        raise ValueError('La prueba reproduce los experimentos de una semilla')
    orig, v5, v6, dst = [Path(s).resolve() for s in (a.original,a.v5,a.v6,a.destino)]
    rutas = [orig,v5,v6,dst]
    if any(x == y or x in y.parents or y in x.parents for i,x in enumerate(rutas) for y in rutas[i+1:]):
        raise ValueError('Los estados deben estar separados')
    ref = {'v5':(v5,'v5_original'), 'v6b':(v6,'v6b')}
    for b,(r,n) in ref.items():
        ruta = r/'scores'/n/f'{a.mes}.json'
        meta = json.loads(ruta.read_text())
        if meta['semillas'] != P.semillas(cfg) or meta['mes'] != a.mes:
            raise ValueError(f'Procedencia incompatible: {ruta}')
        if not ruta.with_suffix('.parquet').is_file():
            raise FileNotFoundError(ruta.with_suffix('.parquet'))
    if not (orig/'esquema'/'esquema.json').is_file():
        raise FileNotFoundError(orig/'esquema'/'esquema.json')
    fuente, destino = Estado(orig), Estado(dst)
    col = cfg['columnas']['id']; resultados = []
    for b,(r,n) in ref.items():
        esperado = json.loads((r/'scores'/n/f'{a.mes}.json').read_text())
        train = E.ventana(fuente,cfg,b,a.mes)
        e = P.elegido(fuente, 'v3' if b == 'v5' else 'v4', a.mes)
        if (esperado['meses_entrenamiento'] != train or esperado['params'] != e['params']
                or esperado['arboles'] != e['arboles'] or esperado['origen_lista'] != cfg['calendario']['origen_listas_produccion']):
            raise ValueError(f'Configuración incompatible con {b}')
        info = E.modelo_base(fuente,destino,cfg,b,a.mes,a.hilos,retrospectivo=True)
        ref_score = P.leer_scores(Estado(r),n,a.mes).set_index(col)['score']
        actual = P.leer_scores(destino,b,a.mes).set_index(col)['score']
        if (not ref_score.index.is_unique or not actual.index.is_unique or len(actual)!=len(ref_score)
                or not actual.index.isin(ref_score.index).all()):
            raise ValueError(f'Cartera incompatible: {b}')
        ref_score = ref_score.reindex(actual.index)
        dif = np.abs(actual.to_numpy()-ref_score.to_numpy())
        info.update(mes=a.mes, clientes=len(actual), max_diferencia=float(dif.max()),
                    iguales=bool(np.array_equal(actual.to_numpy(),ref_score.to_numpy())),
                    equivalentes=bool(np.allclose(actual,ref_score,rtol=0,atol=1e-12)))
        resultados.append(info)
        print(json.dumps(info,ensure_ascii=False),flush=True)
    (dst/f'verificacion_{a.mes}.json').write_text(json.dumps(resultados,indent=2))
    if not all(x['equivalentes'] for x in resultados):
        raise SystemExit('No se reprodujeron los scores: revisar antes de integrar las decisiones.')
    print('v5 y v6b reproducidos. Los scores son retrospectivos; no se usarán en el stacking de producción.')


if __name__ == '__main__':
    main()
