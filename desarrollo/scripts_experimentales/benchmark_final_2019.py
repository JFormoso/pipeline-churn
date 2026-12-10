#!/usr/bin/env python3
"""Benchmark retrospectivo aislado, exclusivamente 2019.
Ciclo completo legacy + v5 en copia descartable; costo de stacking general
medido por separado con scores retrospectivos, nunca para producción.
Exporta solo agregados. Ejecutar desde la raíz del repositorio.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from churn4 import calendario as cal, ciclo, produccion as P
from churn4 import stacking_general as S, prevalencia as PR, envios_robustos as E
from churn4.almacen import Estado
from churn4.config import cargar

MESES = (201908, 201909, 201910, 201911, 201912)
MODELOS = ('v3','v4','v5')
HIST = (201905,201906,201908,201909,201910)


def clonar_archivo(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    # APFS: copy-on-write. Nunca enlaces duros ni simbólicos al estado fuente.
    if sys.platform == 'darwin':
        r = subprocess.run(['cp','-c',str(src),str(dst)], capture_output=True)
        if r.returncode == 0:
            return
    shutil.copy2(src,dst)


def snapshot(fuente, destino, mes, cfg):
    previo = cal.sumar(mes,-1)
    # Solo la historia disponible al cierre del mes previo. No copiar reportes
    # agregados, decisiones futuras, ni longitudinales de otros experimentos.
    for sub in ('crudo','etiquetas','estadisticas','diagnostico','tratado','features',
                'esquema','hpo','scores','decisiones','logs'):
        for p in (fuente/sub).rglob('*'):
            if not p.is_file() or p.is_symlink():
                continue
            rel=p.relative_to(fuente)
            if sub=='features' and len(rel.parts)>2 and '_o' in rel.parts[1] and int(rel.parts[1].split('_o')[1].split('_')[0])>mes:
                continue
            if sub=='features' and p.name=='lista_descarte.json':
                # Metadata de listas: reconstruir si se necesita.
                continue
            if sub not in ('esquema','hpo'):
                # logs se recrean; los de ingesta históricos son útiles al tablero.
                import re
                fechas=re.findall(r'(?<!\d)20\d{4}(?!\d)',p.stem)
                if len(fechas)!=1:
                    continue
                j=int(fechas[0])
                if j>previo or (sub=='etiquetas' and not cal.target_maduro(j,previo)):
                    continue
            clonar_archivo(p,destino/rel)
    e=Estado(destino)
    if e.meses('crudo')[-1]!=previo or not P.desarrollo_listo(e,cfg):
        raise RuntimeError('Snapshot incompleto: falta historia o scores de desarrollo')
    return e


def score(estado, modelo, mes, col):
    d=P.leer_scores(estado,modelo,mes)
    if d is None or not d[col].is_unique or d[col].isna().any() or not np.isfinite(d.score).all():
        raise ValueError(f'Score inválido: {modelo} {mes}')
    return d.set_index(col).score


def panel(f, v5, mes, col, actual=None):
    ss=[score(f,b,mes,col) for b in ('v3','v4')]+[score(v5,'v5_original',mes,col)] if actual is None else [score(actual,b,mes,col) for b in MODELOS]
    ids=ss[0].index
    if any(len(s)!=len(ids) or not ids.isin(s.index).all() for s in ss):
        raise ValueError('Carteras distintas')
    return pd.concat([s.reindex(ids).rename(b) for s,b in zip(ss,MODELOS)],axis=1)


def y_alineado(f,mes,origen,ids,col):
    et=f.vista(origen).etiquetas(mes)
    if (not et[col].is_unique or len(et)!=len(ids) or not et[col].isin(ids).all()
            or not et.madura_en.eq(cal.mes_madurez(mes)).all() or not et.clase_ternaria.isin(PR.CLASES).all()):
        raise ValueError('Etiquetas desalineadas')
    return et.set_index(col).clase_ternaria.reindex(ids).eq('BAJA+2').to_numpy(int)


def comparar(f,v5,estado,cfg,mes):
    if not cal.target_maduro(mes,201912):
        return None
    col=cfg['columnas']['id']; g=cfg['ganancia']
    for b in MODELOS:
        st,n=(v5,'v5_original') if b=='v5' else (f,b)
        ref=json.loads(P._ruta_meta(st,n,mes).read_text())
        nuevo=json.loads(P._ruta_meta(estado,b,mes).read_text())
        if ref['semillas']!=P.semillas(cfg)[:1] or any(ref[k]!=nuevo[k] for k in ('params','arboles','opcion_baja1','meses_entrenamiento','origen_lista')):
            raise ValueError(f'Control de una semilla incompatible: {b} {mes}')
    uno=panel(f,v5,mes,col).mean(axis=1)
    tres=panel(f,v5,mes,col,actual=estado).mean(axis=1).reindex(uno.index)
    if tres.isna().any(): raise ValueError('Cartera distinta del control')
    y=y_alineado(f,mes,201912,uno.index,col)
    filas={}
    for nombre,s in [('una',uno),('tres',tres)]:
        orden=np.argsort(-s.to_numpy(),kind='stable')
        curva=np.r_[0.,np.cumsum(np.where(y[orden],g['acierto'],g['error']))]
        filas[nombre]={'max_retro':float(curva.max()),'score_medio':float(s.mean()),
                       **{f'ganancia_top_{p:g}pct':float(curva[round(p/100*len(y))]) for p in (1,2,2.5,3,4,5)}}
    return {'clientes':len(y),'baja2':int(y.sum()),'spearman':float(uno.rank().corr(tres.rank())),**filas}


def medir_meta(f,v5,estado,cfg,mes):
    """Costo del ajuste y predicción de las cuatro variantes sobre historia real.
    Diagnóstico retrospectivo: no guardar scores, no alterar cortes de producción.
    Los scores históricos son de una semilla y el actual de tres; solo se mide tiempo.
    """
    t0=time.perf_counter(); col=cfg['columnas']['id']
    hist=[j for j in HIST if cal.target_maduro(j,mes)]
    p={j:panel(f,v5,j,col) for j in hist}
    p[mes]=panel(f,v5,mes,col,actual=estado)
    ys={j:y_alineado(f,j,mes,p[j].index,col) for j in hist}
    diag=PR.diagnosticar(estado,cfg,mes)
    pesos={r['mes']:r['peso_robusto'] for r in diag}
    # Para medir ambos modos temporales, mismos rezagos e indicadores que S.matriz.
    def matriz(j,rez):
        a=p[j]; cols=[S._logit(a[b]) for b in MODELOS]
        l0=list(cols)
        for k in rez:
            prev=p.get(cal.sumar(j,-k))
            for i,b in enumerate(MODELOS):
                v=prev[b].reindex(a.index).to_numpy() if prev is not None else np.full(len(a),np.nan)
                falta=np.isnan(v)
                cols.extend([np.where(falta,l0[i],S._logit(np.where(falta,.5,v))),falta.astype(float)])
        return np.column_stack(cols)
    tiempos={}
    for modo in ('contemporaneo','contemporaneo_robusto','temporal','robusto'):
        start=time.perf_counter()
        rez=[] if modo.startswith('contemporaneo') else cfg['stacking_general']['rezagos']
        X=np.vstack([matriz(j,rez) for j in hist]); y=np.concatenate([ys[j] for j in hist])
        w=np.concatenate([np.full(len(ys[j]),pesos.get(j,1.) if modo in S.MODOS_ROBUSTOS else 1.) for j in hist])
        coef,mu,sd,_=S.ajustar(X,y,w,cfg['stacking_general']['lambda_por_fila'])
        pred=S._sigmoid(coef[0]+((matriz(mes,rez)-mu)/sd)@coef[1:])
        if not np.isfinite(pred).all(): raise RuntimeError('Predicción meta no finita')
        tiempos[modo]=round(time.perf_counter()-start,3)
        del X,y,w,pred
        gc.collect()
    # Medir también las referencias y diagnóstico de prevalencia del mes.
    E.referencias(estado,cfg,mes,'promedio',permitir_desarrollo=True)
    return {'meses':hist,'filas':sum(map(len,ys.values())), 'segundos_modos':tiempos,
            'total':round(time.perf_counter()-t0,3)}


def ejecutar(a):
    cfg=cargar(a.config)
    cfg['produccion']['semillas']=3
    cfg['integracion']['activa']=False  # nunca cambiar el corte de producción
    cfg['modelos_extendidos']['sombra']=['v5']
    if cfg['features'].get('rezago_rotura_por_cliente',False): raise ValueError('Recuperación experimental activa')
    fuente=Path(a.original).resolve(); v5=Path(a.v5).resolve()
    if not fuente.is_dir() or not v5.is_dir(): raise FileNotFoundError('Faltan estados experimentales')
    entrada=Path(a.input).resolve() if a.input else fuente.parent/'input'
    archivo=entrada/f'{a.mes}.csv'
    if not archivo.is_file(): raise FileNotFoundError(f'{archivo}; indicar --input con la carpeta de CSV originales')
    salida=Path(a.destino).resolve()
    if salida==fuente or fuente in salida.parents or salida==v5 or v5 in salida.parents:
        raise ValueError('Destino no puede estar dentro de un estado fuente')
    salida.mkdir(parents=True,exist_ok=True)
    reporte=salida/f'{a.mes}_h{a.hilos}.json'
    if reporte.exists(): raise FileExistsError(f'{reporte}; elegir otro --destino para repetir')
    # Estado() sobre fuentes existentes crea directorios estándar si faltan;
    # exigirlos previamente para que las fuentes permanezcan intactas.
    for r in (fuente,v5):
        if not all((r/s).is_dir() for s in Estado.SUBS): raise ValueError(f'Estado incompleto {r}')
    f,v=Estado(fuente),Estado(v5)
    with tempfile.TemporaryDirectory(prefix='churn_benchmark_',dir=salida) as tmp:
        tmp=Path(tmp)
        print(f'Preparando snapshot hasta {cal.sumar(a.mes,-1)} (fuera del cronómetro)',flush=True)
        e=snapshot(fuente,tmp/'estado',a.mes,cfg)
        print(f'{a.mes}: ciclo retrospectivo, 3 semillas, {a.hilos} hilos',flush=True)
        start=time.perf_counter()
        out=ciclo.ciclo_mensual(e,cfg,a.mes,archivo,tmp/'output',a.hilos)
        ciclo_s=time.perf_counter()-start
        if not out['dashboard'] or any(r['reutilizado'] for r in out['modelos'].values()) or set(out['modelos'])!=set(MODELOS):
            raise RuntimeError('Benchmark incompleto o reutilización inesperada')
        for b in MODELOS:
            meta=json.loads(P._ruta_meta(e,b,a.mes).read_text())
            if meta['semillas']!=P.semillas(cfg): raise RuntimeError('Semillas incorrectas')
        print(f'Ciclo: {ciclo_s:.1f} s. Midiendo las cuatro variantes del stacking por separado',flush=True)
        extra=medir_meta(f,v,e,cfg,a.mes)
        calidad=comparar(f,v,e,cfg,a.mes)
        # ru_maxrss: bytes macOS, KiB Linux. Pico del proceso, no RAM de todo el sistema.
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        total=ciclo_s+extra['total']
        resultado={'mes':a.mes,'hilos':a.hilos,'semillas':P.semillas(cfg),
                   'ciclo_legacy_mas_v5_s':round(ciclo_s,3),'etapas_ciclo':out['segundos'],
                   'meta_retrospectivo':extra,'estimacion_conservadora_s':round(total,3),
                   'margen_sobre_900_s':round(900-total,3),'rss_pico_proceso_gib':round(rss/2**30,3),
                   'calidad_a_igual_fraccion':calidad,'advertencia':'Proxy: ciclo legacy + v5, más ajuste retrospectivo de cuatro stackings; no es ciclo integrado 2020. No se guardan scores.'}
        reporte.write_text(json.dumps(resultado,indent=2,allow_nan=False))
        print(json.dumps(resultado,indent=2,allow_nan=False),flush=True)
    print(f'Resultado agregado: {reporte}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mes',type=int,choices=MESES,default=201910)
    ap.add_argument('--hilos',type=int,choices=(6,8),required=True)
    ap.add_argument('--config',default='config/candidato_final.toml')
    ap.add_argument('--original',default='../experimentos/00_original/estado')
    ap.add_argument('--v5',default='../experimentos/02_longitudinal/estado')
    ap.add_argument('--input',help='Carpeta de CSV originales (por defecto 00_original/input)')
    ap.add_argument('--destino',default='../experimentos/benchmark_final_2019')
    ejecutar(ap.parse_args())
