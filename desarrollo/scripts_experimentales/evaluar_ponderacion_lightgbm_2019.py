#!/usr/bin/env python3
"""Desarrollo retrospectivo 2019: sensibilidad de LightGBM a una anomalía BAJA+2.
No modifica estados ni produce scores de producción. Corre desde raíz churn-pipeline-v4.
"""
from __future__ import annotations
import argparse
import gc
import json
import time
from pathlib import Path
from statistics import median
import numpy as np
import pandas as pd
from churn4 import calendario as cal, features, modelos as M, modelos_extendidos as E
from churn4 import produccion as P, target, envios_robustos as R
from churn4.almacen import Estado
from churn4.config import cargar, huella
from comparar_scores_2019 import discriminacion, leer_serie, alinear

EVAL = (201908, 201909, 201910)
HIST = (201905, 201906, *EVAL)
BASES = ('v3', 'v4', 'v5')
FRACS = (.01, .02, .025, .03, .04, .05)
CLASES = {'CONTINUA','BAJA+1','BAJA+2'}

class SoloLectura(Estado):
    def __init__(self, raiz):
        self.raiz = Path(raiz).resolve()
        if not self.raiz.is_dir(): raise FileNotFoundError(self.raiz)
    def escribir_una_vez(self, *a, **kw):
        raise RuntimeError('El experimento no puede escribir en el estado fuente')
    def log_evento(self, *a, **kw):
        raise RuntimeError('Estado fuente de solo lectura')


def etiquetas(fuente, cfg, mes, origen):
    d = fuente.vista(origen).etiquetas(mes)
    col = cfg['columnas']['id']
    if (d.empty or d[col].isna().any() or not d[col].is_unique or
            not d.clase_ternaria.isin(CLASES).all() or
            not d.madura_en.eq(cal.mes_madurez(mes)).all()):
        raise ValueError(f'Etiquetas inválidas: {mes}')
    return d.set_index(col).clase_ternaria


def shock_ids(et, caida, seed):
    # Orden canónico de IDs: la misma muestra se aplica a los tres modelos.
    pos = et[et.eq('BAJA+2')].sort_index().index.to_numpy()
    return pd.Index(np.random.default_rng(seed).choice(pos, round(len(pos)*caida), replace=False))


def alterar(et, ids):
    if not ids.is_unique or not ids.isin(et[et.eq('BAJA+2')].index).all():
        raise ValueError('La supresión debe afectar exclusivamente BAJA+2')
    out = et.copy(); out.loc[ids] = 'CONTINUA'
    return out


def pesos_objetivo(clases, meses, opcion, shock, ids, supresion, peso):
    # Las filas de BAJA+1 mantienen exactamente el tratamiento original.
    c = np.asarray(clases).copy()
    m = np.asarray(meses)
    mask = (m == shock) & pd.Index(ids).isin(supresion)
    if mask.sum() != len(supresion) or not np.all(c[mask] == 'BAJA+2'):
        raise ValueError('La misma supresión no se pudo reproducir en la matriz')
    c[mask] = 'CONTINUA'
    mantener,y,w = target.binario(pd.Series(c), opcion)
    if not mantener.all(): raise ValueError('Este experimento requiere conservar todas las filas')
    wr = w * np.where(m == shock, peso, 1.)
    return y,w,wr


def diag_peso(et, prev, cfg):
    pr = cfg['prevalencia']
    if len(prev) < pr['min_meses']: raise ValueError('Referencia insuficiente')
    ref = median(prev)
    if ref <= 0: raise ValueError('Mediana histórica nula')
    tasa = float(et.eq('BAJA+2').mean()); ratio = tasa/ref
    peso = pr['peso_anomalo'] if ratio < pr['ratio_bajo'] or ratio > pr['ratio_alto'] else 1.
    return tasa,ratio,float(peso)


def modelo_ref(fuente, v5, cfg, b, mes):
    est,n = (v5,'v5_original') if b=='v5' else (fuente,b)
    meta = json.loads(P._ruta_meta(est,n,mes).read_text())
    train = list(cal.rango(cal.sumar(mes,-7),cal.sumar(mes,-2)))
    base = 'v3' if b=='v5' else b
    e = P.elegido(fuente,base,mes) if mes in EVAL else P.elegido(fuente,base,201908)
    orig = cfg['calendario']['origen_listas_produccion'] if mes in EVAL else mes
    if mes not in EVAL:
        train = next(f['entrenar'] for f in cfg['hpo']['folds'] if f['validar']==mes)
    if (meta['mes']!=mes or meta['modelo']!=n or meta['tipo']!=('produccion' if mes in EVAL else 'desarrollo')
        or meta['meses_entrenamiento']!=train or meta['origen_lista']!=orig
        or meta['semillas']!=P.semillas(cfg) or meta['params']!=e['params']
        or meta['arboles']!=e['arboles'] or meta['opcion_baja1']!=e['opcion_baja1']
        or e['opcion_baja1']!=('positivo_0.25' if b=='v4' else 'positivo_0.5')):
        raise ValueError(f'Procedencia incompatible: {b} {mes}')
    if not est.existe('scores',mes,n): raise FileNotFoundError(est.ruta('scores',mes,n))
    return est,n,meta,e,train,orig


def matrices(fuente,v5,cfg,b,mes,info,ets):
    _,_,meta,e,train,orig=info
    if b=='v5':
        cache=meta['longitudinal']
        X,y,w,ids,nombres=E.matriz_v5(fuente,v5,cfg,cache,train,orig,mes,True,e['opcion_baja1'])
        Xt,_,_,idt,nt=E.matriz_v5(fuente,v5,cfg,cache,[mes],orig,mes,False)
        # matriz_v5 concatena por mes, con máscara completa en positivo_0.5.
        mf=np.repeat(train,[len(ets[j]) for j in train])
        if len(mf)!=len(ids): raise ValueError('Filas v5 no coinciden con etiquetas')
    else:
        X,y,w,_,ids,mf,nombres=M.matriz(fuente,cfg,b,train,orig,mes,True,e['opcion_baja1'])
        Xt,_,_,_,idt,_,nt=M.matriz(fuente,cfg,b,[mes],orig,mes,False)
    if nombres!=nt or len(X)!=len(ids) or len(Xt)!=len(idt): raise ValueError('Matrices incompatibles')
    if (set(mf)!=set(train) or not pd.Index(idt).is_unique or pd.Index(idt).hasnans):
        raise ValueError('Meses o IDs inesperados')
    clases=np.empty(len(ids),dtype=object)
    for j in train:
        idx=mf==j; idj=pd.Index(ids[idx]); et=ets[j]
        if not idj.is_unique or idj.hasnans or len(idj)!=len(et) or not idj.isin(et.index).all():
            raise ValueError(f'Cartera de entrenamiento incompatible: {b} {j}')
        clases[idx]=et.reindex(idj).to_numpy()
    mask,yy,ww=target.binario(pd.Series(clases),e['opcion_baja1'])
    if not mask.all() or not np.array_equal(yy,y) or not np.array_equal(ww,w):
        raise ValueError('Target limpio no reproduce la matriz original')
    return X,Xt,ids,mf,clases,idt,y,w


def curva(s,y,g):
    orden=np.argsort(-s,kind='stable'); tp=np.r_[0,np.cumsum(y[orden],dtype=np.int64)]
    return tp*g['acierto']+(np.arange(len(y)+1)-tp)*g['error'],tp


def referencia_limpia(panel,mes,cfg):
    grid=np.r_[0.,P.grilla(cfg)]; total=np.zeros(len(grid))
    prev=[j for j in HIST if cal.target_maduro(j,mes)][-cfg['respaldo']['meses']:]
    for j in prev:
        et,s=panel[j]; gan,_=curva(s,et.eq('BAJA+2').to_numpy(np.int8),cfg['ganancia'])
        total+=gan[np.rint(grid*len(s)).astype(int)]
    return R._optimo(total,grid,cfg['respaldo']['suavizado_puntos'])


def metricas(s,y,k,g,ref):
    gan,tp=curva(s,y,g)
    auc,ap=discriminacion(y,s) if 0<y.sum()<len(y) else (np.nan,np.nan)
    d=dict(clientes=len(y),baja2=int(y.sum()),envios_k=k,aciertos_k=int(tp[k]),
           ganancia_k=float(gan[k]),max_retro=float(gan.max()),envios_max_retro=int(gan.argmax()),
           auc=auc,average_precision=ap,score_medio=float(s.mean()),
           spearman_limpio=float(pd.Series(s).rank().corr(pd.Series(ref).rank())))
    for f in FRACS:
        d[f'ganancia_top_{100*f:g}pct']=float(gan[round(f*len(y))])
    return d


def score_valido(s,ids,idx):
    v=pd.Series(s,index=pd.Index(ids))
    if not v.index.is_unique or v.index.hasnans or not np.isfinite(v).all() or not v.between(0,1).all():
        raise ValueError('Predicción inválida')
    return alinear(v,idx,'predicción').to_numpy()


def atomo(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=True)); tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config/integrado.toml')
    p.add_argument('--original',default='../experimentos/00_original/estado')
    p.add_argument('--v5',default='../experimentos/02_longitudinal/estado')
    p.add_argument('--salida',default='../experimentos/ponderacion_lightgbm_2019')
    p.add_argument('--hilos',type=int,default=6)
    p.add_argument('--meses',type=int,nargs='+',choices=EVAL,default=list(EVAL))
    p.add_argument('--caidas',type=float,nargs='+',default=[.75,.90])
    p.add_argument('--replicas',type=int,default=1)
    p.add_argument('--verificar',action='store_true',help='Solo comprobar fuentes y configuración, sin entrenar')
    p.add_argument('--reanudar',action='store_true')
    a=p.parse_args(); cfg=cargar(a.config)
    cfg['produccion']['semillas']=1 # explícito: mismo seed del desarrollo, no del futuro pipeline
    if (not 1<=a.replicas or a.hilos<1 or not a.caidas or not all(0<c<1 for c in a.caidas)
        or len(set(a.caidas))!=len(a.caidas) or len(set(a.meses))!=len(a.meses)):
        raise ValueError('Parámetros inválidos')
    if (cfg['calendario']['ventana_desde'],cfg['calendario']['ventana_hasta'])!=(7,2) or cfg['features'].get('rezago_rotura_por_cliente',False):
        raise ValueError('Se requiere la configuración original de seis meses y roturas')
    if not 0<cfg['prevalencia']['peso_anomalo']<1: raise ValueError('Peso robusto inválido')
    orig,v5dir,dst=map(lambda s:Path(s).resolve(),(a.original,a.v5,a.salida))
    paths=(orig,v5dir,dst)
    if any(x==y or x in y.parents or y in x.parents for i,x in enumerate(paths) for y in paths[i+1:]):
        raise ValueError('Fuentes y salida deben estar separadas')
    fuente,v5=SoloLectura(orig),SoloLectura(v5dir)
    infos={}; panel={}; limpios={}; idcol=cfg['columnas']['id']
    for m in HIST:
        et=etiquetas(fuente,cfg,m,201912); parts={}
        for b in BASES:
            info=modelo_ref(fuente,v5,cfg,b,m); infos[b,m]=info
            est,n,meta,e,train,o=info
            s=leer_serie(est.ruta('scores',m,n),idcol,'score')
            parts[b]=score_valido(s.to_numpy(),s.index,et.index)
            if m in a.meses:
                sub=features.carpeta(cfg,'v3' if b=='v5' else b,o)
                for j in [*train,m]:
                    if not fuente.existe('features',j,sub): raise FileNotFoundError(fuente.ruta('features',j,sub))
                    if b=='v5' and not v5.existe('longitudinal',j,meta['longitudinal']):
                        raise FileNotFoundError(v5.ruta('longitudinal',j,meta['longitudinal']))
        limpios[m]=parts; panel[m]=(et,np.mean(list(parts.values()),axis=0))
    # Lectura de etiquetas de entrenamiento solo dentro de cada origen.
    planes={}
    for m in a.meses:
        train=infos['v3',m][4]; shock=train[-1]
        ets={j:etiquetas(fuente,cfg,j,m) for j in train}
        prev=[etiquetas(fuente,cfg,j,m).eq('BAJA+2').mean() for j in cal.rango(201901,cal.sumar(shock,-1))
              if 1<=cal.diferencia(shock,j)<=cfg['prevalencia']['ventana']]
        casos={}
        for ci,c in enumerate(a.caidas):
            for rep in range(a.replicas):
                # Identical labels across all strategies; independent test thinning.
                seq=np.random.SeedSequence([200003,m,round(c*1000000),rep]); st,se=seq.spawn(2)
                sup=shock_ids(ets[shock],c,st); obs=alterar(ets[shock],sup)
                tasa,ratio,peso=diag_peso(obs,prev,cfg)
                if peso==1: raise ValueError(f'Shock no detectado: {m} {c} (ratio {ratio:.3f})')
                et=panel[m][0]; persist=alterar(et,shock_ids(et,c,se))
                casos[ci,rep]=(c,sup,tasa,ratio,peso,persist.eq('BAJA+2').to_numpy(np.int8))
        planes[m]=(ets,shock,casos)
        print(f'{m}: train {train}, shock {shock}, {len(casos)} condiciones; fuentes verificadas',flush=True)
    if a.verificar:
        print('Verificación correcta; no se entrenó ni se escribió ningún archivo.'); return
    manifest=dict(tipo='desarrollo_retrospectivo_no_produccion',version=1,meses=a.meses,caidas=a.caidas,replicas=a.replicas,
        hilos=a.hilos,semillas=P.semillas(cfg),config=cfg,fuentes=[str(orig),str(v5dir)],
        huellas={f'{b}_{m}':infos[b,m][2]['huella'] for b in BASES for m in HIST},
        regla='Shock en m-2, BAJA+2 aleatoria a CONTINUA; peso temporal multiplica peso por clase sin normalizar; persistencia simulada en m, no todos los meses intermedios',
        politica='Mismo k de referencia limpia para todos; top fijo; máximos retrospectivos solo diagnóstico; no se ajusta stacking')
    firma=huella(manifest)
    if dst.exists():
        if not a.reanudar or not (dst/'manifiesto.json').exists() or json.loads((dst/'manifiesto.json').read_text())['huella']!=firma:
            raise FileExistsError(f'{dst}: usar --reanudar con idénticos parámetros u otra salida')
    else:
        dst.mkdir(parents=True); atomo(dst/'manifiesto.json',dict(huella=firma,**manifest))
    allrows=[]; allt=[]
    for m in a.meses:
        checkpoint=dst/f'fold_{m}.json'
        if checkpoint.exists():
            d=json.loads(checkpoint.read_text()); allrows+=d['detalle']; allt+=d['tiempos']; continue
        ets,shock,casos=planes[m]; et,avg=panel[m]; idx=et.index
        ytrue=et.eq('BAJA+2').to_numpy(np.int8); f=referencia_limpia(panel,m,cfg); k=round(f*len(et))
        pred={}; tiempos=[]; rows=[]
        for b in BASES:
            t0=time.perf_counter(); info=infos[b,m]; e=info[3]
            X,Xt,ids,mf,clases,idt,y,w=matrices(fuente,v5,cfg,b,m,info,ets)
            print(f'{m} {b}: matrices {X.shape} en {time.perf_counter()-t0:.1f}s',flush=True)
            # Control de reproducción completo en el primer fold (también si se pide un único mes).
            if m==a.meses[0]:
                sc,seg=P._entrenar_y_puntuar(cfg,e,X,y,w,Xt,a.hilos)
                actual=score_valido(sc,idt,idx); dif=float(np.max(np.abs(actual-limpios[m][b])))
                print(f'{m} {b}: control limpio diferencia máxima {dif:.3g}',flush=True)
                if not np.allclose(actual,limpios[m][b],rtol=0,atol=1e-12):
                    raise RuntimeError(f'No se reproduce el score original de {b}; detener comparación')
                tiempos.append(dict(mes=m,modelo=b,caida=0,replica=0,estrategia='control_limpio',**seg))
            for (ci,rep),(c,sup,tasa,ratio,peso,_) in casos.items():
                yy,wa,wr=pesos_objetivo(clases,mf,e['opcion_baja1'],shock,ids,sup,peso)
                for modo,ww in [('adaptativo',wa),('robusto',wr)]:
                    sc,seg=P._entrenar_y_puntuar(cfg,e,X,yy,ww,Xt,a.hilos)
                    pred[ci,rep,modo,b]=score_valido(sc,idt,idx)
                    tiempos.append(dict(mes=m,modelo=b,caida=c,replica=rep,estrategia=modo,**seg))
                    print(f'{m} {b} caída={c:.0%} réplica={rep+1} {modo}: {seg}',flush=True)
            del X,Xt,ids,mf,clases,idt,y,w; gc.collect()
        for (ci,rep),(c,sup,tasa,ratio,peso,yp) in casos.items():
            for b in (*BASES,'ensamble'):
                clean=avg if b=='ensamble' else limpios[m][b]
                candidatos={'limpio_referencia':clean}
                for modo in ('adaptativo','robusto'):
                    candidatos[modo]=np.mean([pred[ci,rep,modo,z] for z in BASES],axis=0) if b=='ensamble' else pred[ci,rep,modo,b]
                for escenario,yy in [('recuperacion',ytrue),('persistencia',yp)]:
                    for modo,s in candidatos.items():
                        rows.append(dict(mes=m,mes_anomalo=shock,caida=c,replica=rep,modelo=b,escenario=escenario,
                            estrategia=modo,suprimidas_train=len(sup),tasa_train=tasa,ratio_train=ratio,peso_anomalo=peso,
                            fraccion_k=f,**metricas(s,yy,k,cfg['ganancia'],clean)))
        for b in (*BASES,'ensamble'):
            clean=avg if b=='ensamble' else limpios[m][b]
            rows.append(dict(mes=m,mes_anomalo=shock,caida=0.,replica=0,modelo=b,escenario='normal',estrategia='limpio_referencia',
                fraccion_k=f,**metricas(clean,ytrue,k,cfg['ganancia'],clean)))
        atomo(checkpoint,dict(detalle=rows,tiempos=tiempos)); allrows+=rows; allt+=tiempos
        print(f'{m}: fold terminado y guardado',flush=True)
    detalle=pd.DataFrame(allrows); tiempos=pd.DataFrame(allt)
    detalle.to_csv(dst/'detalle.csv',index=False); tiempos.to_csv(dst/'tiempos.csv',index=False)
    cols=['ganancia_k','aciertos_k','max_retro','auc','average_precision','score_medio','spearman_limpio',*[f'ganancia_top_{100*f:g}pct' for f in FRACS]]
    keys=['modelo','escenario','caida','estrategia']
    resumen=detalle.groupby(keys,as_index=False)[cols].mean(); resumen.to_csv(dst/'resumen.csv',index=False)
    pair=detalle[detalle.estrategia.isin(['adaptativo','robusto'])].pivot(index=['mes','caida','replica','modelo','escenario'],columns='estrategia',values=cols)
    delta=pair.xs('robusto',axis=1,level=1)-pair.xs('adaptativo',axis=1,level=1)
    delta=delta.add_prefix('delta_robusto_').reset_index(); delta.to_csv(dst/'diferencias_pareadas.csv',index=False)
    print(resumen[resumen.modelo.eq('ensamble')][keys+['ganancia_k','max_retro','auc']].round(5).to_string(index=False))
    print(f'Resultados agregados: {dst}')

if __name__=='__main__': main()
