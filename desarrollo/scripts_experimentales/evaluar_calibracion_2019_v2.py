#!/usr/bin/env python3
"""Diagnóstico retrospectivo, exclusivamente 2019. No escribe en estados del pipeline.
Reutiliza el ajuste logístico de producción, pero NO genera scores de producción.
Mayo/junio son scores de desarrollo, y no hay historia completa de rezagos.
"""
from __future__ import annotations
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '4')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from churn4.config import cargar
from churn4 import calendario as cal, stacking_general as S, envios_robustos as E, produccion as P
from comparar_combinaciones_2019 import leer_mes, HIST, EVAL
from comparar_scores_2019 import discriminacion

MODELOS = ('v3_original','v4_original','v5_original')

def matriz(panel, mes, rezagos):
    actual = panel[mes][0]
    ids = actual.index
    l0 = [S._logit(actual[b]) for b in MODELOS]
    cols = list(l0)
    for k in rezagos:
        prev = panel.get(cal.sumar(mes, -k))
        for b, l in zip(MODELOS, l0):
            v = prev[0][b].reindex(ids).to_numpy() if prev is not None else np.full(len(ids), np.nan)
            falta = np.isnan(v)
            cols.extend([np.where(falta,l,S._logit(np.where(falta,.5,v))),falta.astype(float)])
    return np.column_stack(cols)

def ajustar(X, y, meses, target, pesos, lam):
    xx = np.vstack([X[j] for j in meses])
    yy = np.concatenate([y[j] for j in meses])
    a = np.concatenate([np.full(len(y[j]),pesos.get(j,1.)) for j in meses])
    w,mu,sd,_ = S.ajustar(xx,yy,a,lam)
    return S._sigmoid(w[0]+((X[target]-mu)/sd) @ w[1:])

def suprimir(y, caida, rng):
    y = y.copy()
    pos = np.flatnonzero(y)
    n = round(caida*len(pos))
    if n:
        y[rng.choice(pos, n, replace=False)] = 0
    return y

def curva(s,y,g):
    order = np.argsort(-s,kind='stable')
    tp = np.r_[0,np.cumsum(y[order],dtype=np.int64)]
    return tp*g['acierto']+(np.arange(len(y)+1)-tp)*g['error'], tp

def ref_fraccion(scores,y,meses,pesos,cfg):
    grid = np.r_[0.,P.grilla(cfg)]
    total = np.zeros(len(grid))
    for j in meses:
        gan,_ = curva(scores[j],y[j],cfg['ganancia'])
        k = np.rint(grid*len(y[j])).astype(int).clip(0,len(y[j]))
        total += pesos.get(j,1.)*gan[k]
    return E._optimo(total,grid,cfg['respaldo']['suavizado_puntos'])

def metrica(score,y,k,g,probabilidad):
    gan,tp = curva(score,y,g)
    d = dict(clientes=len(y),baja2=int(y.sum()),envios=int(k),aciertos=int(tp[k]),
             ganancia=int(gan[k]),max_retro=int(gan.max()),
             ganancia_top3=int(gan[round(.03*len(y))]))
    if y.sum() and y.sum()<len(y):
        d['auc'],d['average_precision'] = discriminacion(y,score)
    if probabilidad:
        p = np.clip(score,1e-12,1-1e-12)
        d.update(tasa_real=float(y.mean()),prob_media=float(score.mean()),
                 esperados=float(score.sum()),brier=float(np.mean((score-y)**2)),
                 logloss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
                 precision_contactos=float(tp[k]/k) if k else np.nan,
                 prob_media_contactos=float(score[np.argsort(-score,kind='stable')[:k]].mean()) if k else np.nan,
                 ganancia_esperada=float((g['acierto']-g['error'])*score[np.argsort(-score,kind='stable')[:k]].sum()+k*g['error']))
    return d

def evaluar(panel,tasas,cfg,replicas,caidas=(.75,.90)):
    X = {m:matriz(panel,m,cfg['stacking_general']['rezagos']) for m in HIST}
    X0 = {m:matriz(panel,m,[]) for m in HIST}
    y = {m:panel[m][1] for m in HIST}
    avg = {m:panel[m][0][list(MODELOS)].mean(axis=1).to_numpy() for m in HIST}
    g=cfg['ganancia']; umbral=-g['error']/(g['acierto']-g['error'])
    lam=cfg['stacking_general']['lambda_por_fila']; pr=cfg['prevalencia']
    filas=[]; bins=[]
    limites=np.array([0,.001,.005,.01,.025,.05,.1,.2,1.0000001])
    for mes in EVAL:
        meses=[j for j in HIST if cal.target_maduro(j,mes)][-cfg['stacking_general']['max_meses']:]
        # Se reduce SOLO para este diagnóstico: producción mantiene mínimo 3.
        if len(meses)<2: raise ValueError('Historia insuficiente para diagnóstico')
        shock=meses[-1]
        ref=[v for j,v in tasas.items() if 1<=cal.diferencia(shock,j)<=pr['ventana']]
        if len(ref)<pr['min_meses']: raise ValueError('Referencia insuficiente para simular anomalía')
        med=float(np.median(ref))
        print(f'{mes}: entrenamiento retrospectivo {meses}; shock histórico {shock}',flush=True)
        for caida,n in [(0.,1),*((c,replicas) for c in caidas)]:
            for replica in range(n):
                rng=np.random.default_rng(np.random.SeedSequence([200003,mes,int(caida*100),replica]))
                ys=dict(y); ys[shock]=suprimir(y[shock],caida,rng)
                ratio=float(ys[shock].mean()/med)
                peso=pr['peso_anomalo'] if ratio<pr['ratio_bajo'] or ratio>pr['ratio_alto'] else 1.
                adapt=ajustar(X,ys,meses,mes,{},lam)
                robust=adapt if peso==1 else ajustar(X,ys,meses,mes,{shock:peso},lam)
                f_a=ref_fraccion(avg,ys,meses,{},cfg)
                f_r=ref_fraccion(avg,ys,meses,{shock:peso},cfg)
                candidatos={'promedio_adaptativo':(avg[mes],round(f_a*len(y[mes])),False),
                           'promedio_intermedio':(avg[mes],round((f_a+f_r)*.5*len(y[mes])),False),
                           'temporal':(adapt,int((adapt>=umbral).sum()),True),
                           'robusto':(robust,int((robust>=umbral).sum()),True),
                           'mezcla_prob_50':((adapt+robust)/2,int((((adapt+robust)/2)>=umbral).sum()),True)}
                # Comparar también el stacking sin rezagos bajo los mismos shocks.
                p=ajustar(X0,ys,meses,mes,{},lam)
                q=p if peso==1 else ajustar(X0,ys,meses,mes,{shock:peso},lam)
                candidatos['contemporaneo']=(p,int((p>=umbral).sum()),True)
                candidatos['contemporaneo_robusto']=(q,int((q>=umbral).sum()),True)
                escenarios={'normal' if not caida else 'recuperacion':y[mes]}
                if caida: escenarios['persistencia']=suprimir(y[mes],caida,rng)
                for escenario,yy in escenarios.items():
                    for nombre,(s,k,prob) in candidatos.items():
                        filas.append(dict(mes=mes,meses_train=','.join(map(str,meses)),mes_anomalo=shock,
                            caida=caida,replica=replica,escenario=escenario,politica=nombre,
                            ratio_historico=ratio,peso_robusto=peso,**metrica(s,yy,k,g,prob)))
                        if not caida and prob:
                            for a,b in zip(limites[:-1],limites[1:]):
                                mask=(s>=a)&(s<b)
                                if mask.any(): bins.append(dict(mes=mes,politica=nombre,desde=a,hasta=min(1.,b),
                                    clientes=int(mask.sum()),baja2=int(yy[mask].sum()),prob_media=float(s[mask].mean()),
                                    tasa_real=float(yy[mask].mean())))
    return pd.DataFrame(filas),pd.DataFrame(bins)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config/integrado.toml'))
    p.add_argument('--original',type=Path,default=Path('../experimentos/00_original/estado'))
    p.add_argument('--v5',type=Path,default=Path('../experimentos/02_longitudinal/estado'))
    p.add_argument('--v6',type=Path,default=Path('../experimentos/03_ventana_corta/estado'))
    p.add_argument('--tasas',type=Path,default=Path('../experimentos/robustez_envios_2019/tasas_2019.csv'))
    p.add_argument('--salida',type=Path,default=Path('../experimentos/calibracion_2019_v2'))
    p.add_argument('--replicas',type=int,default=5)
    a=p.parse_args(); cfg=cargar(a.config)
    if a.salida.exists(): raise FileExistsError(f'{a.salida}: elegir otra salida')
    if a.replicas<1: raise ValueError('Se necesita al menos una réplica')
    panel={}
    for mes in HIST:
        et,partes,_=leer_mes((a.original,a.v5,a.v6),mes,cfg['columnas']['id'])
        d=pd.DataFrame({b:partes[b].reindex(et.index) for b in MODELOS})
        if not np.isfinite(d.to_numpy()).all() or not ((d>=0)&(d<=1)).all().all(): raise ValueError('Scores inválidos')
        panel[mes]=(d,et.eq('BAJA+2').to_numpy(np.int8))
    tasas=pd.read_csv(a.tasas)
    if list(tasas['mes'])!=list(range(201901,201911)):
        raise ValueError('Se requieren exclusivamente tasas maduras enero–octubre 2019')
    ts=dict(zip(tasas.mes,tasas.tasa_baja2))
    for j in HIST:
        if not np.isclose(ts[j],panel[j][1].mean(),rtol=0,atol=1e-12): raise ValueError('Tasa incompatible')
    detalle,bins=evaluar(panel,ts,cfg,a.replicas)
    resumen=detalle.groupby(['escenario','caida','politica'],as_index=False).agg(
        n=('ganancia','size'),ganancia_media=('ganancia','mean'),envios_medios=('envios','mean'),
        aciertos_medios=('aciertos','mean'),brier_medio=('brier','mean'),logloss_medio=('logloss','mean'),
        tasa_real_media=('tasa_real','mean'),prob_media=('prob_media','mean'),
        auc_medio=('auc','mean'),ap_media=('average_precision','mean'))
    a.salida.mkdir(parents=True)
    detalle.to_csv(a.salida/'detalle.csv',index=False)
    bins.to_csv(a.salida/'calibracion_intervalos.csv',index=False)
    resumen.to_csv(a.salida/'resumen.csv',index=False)
    (a.salida/'manifiesto.json').write_text(json.dumps({'tipo':'desarrollo_retrospectivo_no_produccion',
        'meses':list(HIST),'evaluacion':list(EVAL),'modelos':list(MODELOS),'replicas':a.replicas,
        'extension':'Contemporaneo adaptativo y robusto en todos los escenarios; mismas semillas y shocks',
        'config_stacking':cfg['stacking_general'],'config_prevalencia':cfg['prevalencia'],
        'advertencia':'Mayo/junio seleccionados en HPO; mínimos de historia relajados solo para diagnóstico; shocks de etiquetas con rankings fijos.'},indent=2))
    mostrar=resumen[['escenario','caida','politica','ganancia_media','envios_medios']].copy()
    mostrar['ganancia_media']=mostrar['ganancia_media']/1e6
    print(mostrar.round(3).to_string(index=False)); print(f'Resultados: {a.salida}')

if __name__=='__main__': main()
