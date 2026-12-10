#!/usr/bin/env python3
"""Experimento v6 de desarrollo 2019: ventana corta y tratamiento BAJA+1.
Lee las matrices v4 originales y los scores existentes. No modifica producción.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from churn4 import calendario as cal, features, produccion as P, target
from churn4.almacen import Estado
from churn4.config import cargar, huella
from comparar_scores_2019 import ranking, discriminacion, leer_serie, alinear
from experimentar_v5 import plan as plan_base, validar_fuentes, EVAL, HIST, FRACCIONES

VERSION = 'v6-exp-1'
OPCIONES = {'v6a': 'positivo_0.25', 'v6b': 'negativo'}


def plan(cfg, hasta):
    base = plan_base(cfg, hasta)
    out = []
    for m, train, origen, tipo in base:
        corta = cal.ventana_entrenamiento(m, 4, 2)
        if not set(corta).issubset(train) or origen > m:
            raise ValueError(f'Ventana corta incompatible con baseline {m}')
        out.append((m, corta, origen, tipo))
    return out


def candidatos_y_componentes(fuentes, v5, destino):
    componentes = {f'{v}_{n}': (estado, v) for n, estado in fuentes.items() for v in ('v3', 'v4')}
    componentes |= {f'v5_{n}': (v5, f'v5_{n}') for n in fuentes}
    candidatos = {k: [k] for k in componentes}
    candidatos |= {'A_original': ['v3_original', 'v4_original'],
                   'D_mixto': ['v3_alternativo', 'v4_original']}
    for n in fuentes:
        candidatos[f'v5_{n}_mas_v4orig'] = [f'v5_{n}', 'v4_original']
        candidatos[f'A_mas_v5_{n}'] = [*candidatos['A_original'], f'v5_{n}']
        candidatos[f'D_mas_v5_{n}'] = [*candidatos['D_mixto'], f'v5_{n}']
    for v in OPCIONES:
        componentes[v] = (destino, v)
        candidatos[v] = [v]
        for nombre, base in [('v4orig', ['v4_original']), ('v5orig', ['v5_original']),
                             ('v3orig', ['v3_original']), ('v4orig_v5orig', ['v4_original','v5_original']),
                             ('A', candidatos['A_original'])]:
            candidatos[f'{v}_mas_{nombre}'] = [v, *base]
    return candidatos, componentes


def validar_v5(cfg, v5, elecciones, folds):
    firma = json.loads((v5.raiz/'v5_manifiesto.json').read_text())['huella']
    for n in ('original','alternativo'):
        modelo = f'v5_{n}'
        e = elecciones[n,'v3']
        for m, train, origen, tipo in folds:
            meta = json.loads(P._ruta_meta(v5, modelo, m).read_text())
            esperado = P._procedencia(cfg, modelo, e, train, origen, m, tipo)
            if meta.get('huella') != huella(esperado['huella'],firma,modelo) or meta.get('longitudinal') != firma:
                raise ValueError(f'Procedencia v5 incompatible: {modelo}/{m}')
            if not v5.existe('scores',m,modelo):
                raise FileNotFoundError(f'Falta score {modelo}/{m}')
    return firma


def matriz(fuente, cfg, meses, origen, decision, con_target):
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

def evaluar(cfg, fuentes, v5, destino, hasta, salida):
    meses_eval = [m for m in EVAL if m <= hasta]
    hist = HIST[:2] + meses_eval
    candidatos, componentes = candidatos_y_componentes(fuentes, v5, destino)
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
    # Control adicional: reproducir todas las métricas del experimento v5.
    previo = pd.read_csv(v5.raiz/'comparacion'/str(hasta)/'resumen.csv').set_index('modelo')
    if not previo.index.isin(resumen.index).all():
        raise ValueError('Faltan candidatos de v5 en la comparación')
    for col in previo.columns:
        if col not in resumen or not np.allclose(resumen.loc[previo.index,col], previo[col],rtol=0,atol=1e-6):
            raise ValueError(f'Baseline v5 no reproducido: {col}')
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida/'detalle_mensual.csv',index=False)
    resumen.to_csv(salida/'resumen.csv')
    pd.DataFrame(corr).to_csv(salida/'correlaciones.csv',index=False)
    pd.DataFrame(curvas_csv).to_csv(salida/'curvas_ganancia.csv',index=False)
    print('Baselines A y v5 reproducidos. Ganancias en millones:')
    print((resumen[['ganancia_historica','ganancia_max_retro','ganancia_3pct']]/1e6).round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config/experimental.toml'))
    p.add_argument('--original',type=Path,default=Path('../experimentos/00_original/estado'))
    p.add_argument('--alternativo',type=Path,default=Path('../experimentos/01_alternativo/estado'))
    p.add_argument('--v5',type=Path,default=Path('../experimentos/02_longitudinal/estado'))
    p.add_argument('--destino',type=Path,default=Path('../experimentos/03_ventana_corta/estado'))
    # Se usan los mismos cortes de evaluación ya guardados por v5.
    p.add_argument('--hasta',type=int,choices=[201908,201910],default=201910)
    p.add_argument('--hilos',type=int,default=6)
    p.add_argument('--verificar',action='store_true')
    args=p.parse_args()
    if args.hilos < 1:
        p.error('--hilos debe ser positivo')
    rutas=[x.resolve() for x in (args.original,args.alternativo,args.v5,args.destino)]
    if any(a==b or a in b.parents or b in a.parents for i,a in enumerate(rutas) for b in rutas[i+1:]):
        raise ValueError('Los cuatro estados deben estar separados')
    if not all((r/'esquema'/'esquema.json').is_file() for r in rutas[:2]) or not (rutas[2]/'v5_manifiesto.json').is_file():
        raise FileNotFoundError('Faltan los estados de referencia')
    cfg=cargar(args.config)
    fuentes={'original':Estado(rutas[0]),'alternativo':Estado(rutas[1])}
    fuente=fuentes['original']; v5=Estado(rutas[2])
    base=plan_base(cfg,args.hasta); folds=plan(cfg,args.hasta)
    elecciones=validar_fuentes(cfg,fuentes,base)
    e=elecciones['original','v4']
    if e['opcion_baja1'] != OPCIONES['v6a']:
        raise ValueError('El peso BAJA+1 de v4 no coincide con el supuesto v6a')
    firma_v5=validar_v5(cfg,v5,elecciones,base)
    if not (v5.raiz/'comparacion'/str(args.hasta)/'resumen.csv').is_file():
        raise FileNotFoundError('Falta el resumen del corte de evaluación v5')
    for m,train,origen,tipo in folds:
        sub=features.carpeta(cfg,'v4',origen)
        for t in [*train,m]:
            if not fuente.vista(m).existe('features',t,sub):
                raise FileNotFoundError(f'Falta matriz v4: {fuente.ruta("features",t,sub)}')
        for t in train:
            if not fuente.vista(m).existe('etiquetas',t):
                raise FileNotFoundError(f'Falta etiqueta madura {t} en {m}')
    print('Folds v6:',folds)
    print('Hiperparámetros v4 original:',json.dumps(e,ensure_ascii=False))
    print('Opciones BAJA+1:',OPCIONES,'; semillas:',P.semillas(cfg))
    if args.verificar:
        print('Configuración, procedencia, matrices v4 y scores v5 verificados. No se entrenó.')
        return
    destino=Estado(rutas[3])
    firma=huella(VERSION,cfg['features'],cfg['roturas'],cfg['lgbm_fijos'],cfg['produccion'],cfg['columnas'],
                 cfg['calendario'],cfg['hpo'],e,OPCIONES,firma_v5,list(map(str,rutas[:3])),args.hilos)
    manifiesto=destino.raiz/'v6_manifiesto.json'
    if manifiesto.exists() and json.loads(manifiesto.read_text())['huella']!=firma:
        raise ValueError('Destino incompatible; elegí otro --destino')
    if not manifiesto.exists():
        if (destino.raiz/'scores').exists() or (destino.raiz/'comparacion').exists():
            raise ValueError('Destino contiene artefactos sin manifiesto v6')
        manifiesto.write_text(json.dumps(dict(huella=firma,version=VERSION,fuentes=list(map(str,rutas[:3])),
            v5=firma_v5,hiperparametros=e,opciones=OPCIONES,hilos=args.hilos,ventana=[4,2]),indent=2))
    for m,train,origen,tipo in folds:
        pendientes=[]
        for modelo,opcion in OPCIONES.items():
            elegido={**e,'opcion_baja1':opcion}
            meta=P._procedencia(cfg,modelo,elegido,train,origen,m,tipo)
            meta |= dict(huella=huella(meta['huella'],firma,modelo),fuente_features='v4',
                definicion_experimental_hasta=201912,hiperparametros_base_disponibles_desde=e['disponible_desde'],
                uso='desarrollo retrospectivo; no stacking de producción')
            if not P._ya_hecho(destino,modelo,m,meta):
                if destino.existe('scores',m,modelo) or P._ruta_meta(destino,modelo,m).exists():
                    raise ValueError(f'Score parcial {modelo}/{m}; revisar antes de continuar')
                pendientes.append((modelo,elegido,meta))
        if not pendientes:
            print(f'{m}: scores reutilizados',flush=True); continue
        t0=time.perf_counter()
        X,clases,_,nombres=matriz(fuente,cfg,train,origen,m,True)
        Xt,_,ids,nombres_t=matriz(fuente,cfg,[m],origen,m,False)
        if nombres!=nombres_t:
            raise ValueError('Esquemas train/test distintos')
        print(f'{m}: train {X.shape}; test {Xt.shape}; matrices {time.perf_counter()-t0:.1f}s',flush=True)
        for modelo,elegido,meta in pendientes:
            y,w=objetivos(clases,elegido['opcion_baja1'])
            score,seg=P._entrenar_y_puntuar(cfg,elegido,X,y,w,Xt,args.hilos)
            if not np.isfinite(score).all():
                raise ValueError('Scores no finitos')
            meta |= dict(filas_entrenamiento=len(y),filas_puntuadas=len(ids),segundos=seg,n_features=len(nombres),
                         positivos=int(y.sum()),baja1=int((clases=='BAJA+1').sum()),baja2=int((clases=='BAJA+2').sum()))
            P._guardar(destino,cfg,modelo,m,ids,score,meta)
            print(f'{m} {modelo}: {seg}; positivos={y.sum()}',flush=True)
        del X,Xt,clases,ids,y,w
    evaluar(cfg,fuentes,v5,destino,args.hasta,destino.raiz/'comparacion'/str(args.hasta))


if __name__=='__main__':
    main()
