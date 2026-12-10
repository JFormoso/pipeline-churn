from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

# Los scripts experimentales viven en la raíz del repo, no en el paquete instalado.
ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTOS = ROOT / "desarrollo/scripts_experimentales"
if str(EXPERIMENTOS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTOS))
import experimentar_v6 as V
import experimentar_v5 as V5
from churn4.config import cargar
from churn4 import calendario as cal, produccion as P, modelos as M
from churn4.almacen import Estado


def cfg():
    c = cargar(ROOT/'config/config.toml')
    c['produccion']['semillas'] = 1
    return c


def test_folds():
    folds = V.plan(cfg(),201910)
    assert [(m,t) for m,t,_,_ in folds] == [
        (201905,[201901,201902,201903]), (201906,[201902,201903,201904]),
        (201908,[201904,201905,201906]), (201909,[201905,201906,201907]),
        (201910,[201906,201907,201908])]
    assert all(cal.target_maduro(t,m) for m,ts,_,_ in folds for t in ts)
    assert V.plan(cfg(),201908)==folds[:3]


def test_objetivos():
    c=np.array(['BAJA+1','CONTINUA','BAJA+2'])
    y,w=V.objetivos(c,V.OPCIONES['v6a'])
    np.testing.assert_array_equal(y,[1,0,1]); np.testing.assert_array_equal(w,[.25,1,1])
    y,w=V.objetivos(c,V.OPCIONES['v6b'])
    np.testing.assert_array_equal(y,[0,0,1]); np.testing.assert_array_equal(w,[1,1,1])


class FuenteMemoria:
    def __init__(self):
        self.meses_leidos=[]
    def vista(self,decision):
        return self
    def leer(self,tipo,m,sub):
        assert tipo=='features' and sub.startswith('v4_')
        self.meses_leidos.append(m)
        return pd.DataFrame({'numero_de_cliente':[7,4,2],'foto_mes':m,'monto':[0.,np.nan,5.]})
    def etiquetas(self,m):
        return pd.DataFrame({'numero_de_cliente':[2,7,4],'clase_ternaria':['BAJA+2','BAJA+1','CONTINUA'],
                             'madura_en':cal.mes_madurez(m)})


def test_matriz_orden_y_na():
    f=FuenteMemoria()
    x,c,ids,nombres=V.matriz(f,cfg(),[201904,201905,201906],201908,201908,True)
    assert x.shape==(9,1) and x.dtype==np.float32 and nombres==['monto']
    assert c.tolist()==['BAJA+1','CONTINUA','BAJA+2']*3
    assert ids.tolist()==[7,4,2]*3
    assert x[0,0]==0 and np.isnan(x[1,0])
    assert f.meses_leidos==[201904,201905,201906]


def test_matriz_rechaza_futuro():
    f=FuenteMemoria()
    with pytest.raises(ValueError,match='futura'):
        V.matriz(f,cfg(),[201907],201908,201908,True)
    with pytest.raises(ValueError,match='futura'):
        V.matriz(f,cfg(),[201906],201909,201908,True)
    assert not f.meses_leidos


def test_matriz_rechaza_etiquetas_incompletas():
    f=FuenteMemoria(); et=f.etiquetas(201906).iloc[:2]
    f.etiquetas=lambda m:et
    with pytest.raises(ValueError,match='Etiquetas inválidas'):
        V.matriz(f,cfg(),[201906],201908,201908,True)


def test_candidatos():
    cand,comp=V.candidatos_y_componentes({'original':0,'alternativo':1},2,3)
    assert len(cand)==26 and len(comp)==8
    assert cand['A_mas_v5_original']==['v3_original','v4_original','v5_original']
    assert cand['v6b_mas_v4orig_v5orig']==['v6b','v4_original','v5_original']
    assert all(len(v)<=3 and len(v)==len(set(v)) and set(v)<=set(comp) for v in cand.values())


def test_entrenamiento_real_lightgbm():
    rng=np.random.default_rng(52)
    x=rng.normal(size=(900,5)).astype('float32')
    c=np.where(x[:,0]>1.2,'BAJA+2',np.where(x[:,1]>1.2,'BAJA+1','CONTINUA'))
    e={'params':{'learning_rate':.1,'num_leaves':15,'min_data_frac':.01,'feature_fraction':.8,'bagging_fraction':.8},'arboles':5}
    preds=[]
    for op in V.OPCIONES.values():
        y,w=V.objetivos(c,op)
        s,_=P._entrenar_y_puntuar(cfg(),e,x,y,w,x[:100],2)
        assert s.shape==(100,) and np.isfinite(s).all()
        preds.append(s)
    assert not np.allclose(*preds)


def test_evaluacion_reproduce_v5(tmp_path,monkeypatch):
    # Almacenamiento simulado en memoria; lógica de ranking y evaluación real.
    c=cfg(); fuentes={k:Estado(tmp_path/k) for k in ('original','alternativo')}
    v5=Estado(tmp_path/'v5'); v6=Estado(tmp_path/'v6'); rng=np.random.default_rng(4)
    tablas={}; n=2000; ids=np.arange(n); col=c['columnas']['id']
    for m in V.HIST:
        y=np.zeros(n,dtype=int); y[:40]=1
        et=pd.DataFrame({col:ids,'clase_ternaria':np.where(y,'BAJA+2','CONTINUA'),'madura_en':cal.mes_madurez(m)})
        tablas[fuentes['original'].ruta('etiquetas',m)]=et
        for estado,modelos in [(fuentes['original'],['v3','v4']),(fuentes['alternativo'],['v3','v4']),(v5,['v5_original','v5_alternativo']),(v6,['v6a','v6b'])]:
            for modelo in modelos:
                s=rng.random(n)+y*.6
                tablas[estado.ruta('scores',m,modelo)]=pd.DataFrame({col:ids,'score':s})
        est=fuentes['original']; a=tablas[est.ruta('scores',m,'v3')]; b=tablas[est.ruta('scores',m,'v4')]
        tablas[est.ruta('scores',m,'promedio')]=pd.DataFrame({col:ids,'score':(a.score+b.score)/2})
    def leer(path,columns=None,**kwargs):
        f=tablas[Path(path)]
        return f.copy() if columns is None else f[columns].copy()
    monkeypatch.setattr(pd,'read_parquet',leer)
    est=fuentes['original']; filas=[]
    for m in V.EVAL:
        prev=[t for t in V.HIST if cal.target_maduro(t,m)][-c['respaldo']['meses']:]
        grid=P.grilla(c); total=np.zeros(len(grid))
        for t in prev:
            s=tablas[est.ruta('scores',t,'promedio')].score.to_numpy()
            yy=tablas[est.ruta('etiquetas',t)].clase_ternaria.eq('BAJA+2').to_numpy()
            g=M.curva_ganancia(yy,s,c['ganancia']['acierto'],c['ganancia']['error'])
            total+=g[np.clip(np.round(grid*n).astype(int),1,n)-1]
        w=c['respaldo']['suavizado_puntos']; q=round(grid[np.argmax(np.convolve(total,np.ones(w)/w,'same'))]*n)
        s=tablas[est.ruta('scores',m,'promedio')].score.to_numpy()
        yy=tablas[est.ruta('etiquetas',m)].clase_ternaria.eq('BAJA+2').to_numpy()
        g=M.curva_ganancia(yy,s,c['ganancia']['acierto'],c['ganancia']['error'])
        filas.append(dict(mes=m,envios=q,aciertos=int(yy[np.argsort(-s,kind='stable')[:q]].sum()),ganancia=g[q-1] if q else 0,ganancia_max_retro=max(0,g.max())))
    (est.raiz/'reporte').mkdir(); pd.DataFrame(filas).to_csv(est.raiz/'reporte'/'ganancias.csv',index=False)
    V5.evaluar(c,fuentes,v5,201910,v5.raiz/'comparacion'/'201910')
    salida=v6.raiz/'comparacion'/'201910'; V.evaluar(c,fuentes,v5,v6,201910,salida)
    res=pd.read_csv(salida/'resumen.csv'); assert len(res)==26
    assert set(['v6a','v6b'])<=set(res.modelo)
    for nombre in ('detalle_mensual','correlaciones','curvas_ganancia'):
        assert (salida/f'{nombre}.csv').is_file()
