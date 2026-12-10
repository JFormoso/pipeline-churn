import numpy as np
import pytest
from churn4 import envios_robustos as E, produccion as P
from churn4.config import cargar
from test_stacking_general import caso

@pytest.fixture
def datos(caso):
    e,cfg=caso
    cfg.update(cargar('config/envios_experimental.toml'))
    for j in e.meses('scores','v3'):
        d=e.leer('scores',j,'v3')
        P._guardar(e,cfg,'promedio',j,d[cfg['columnas']['id']],d['score'],dict(mes=j,tipo='produccion',huella=str(j)))
    return e,cfg


def test_igual_sin_anomalia(datos):
    e,cfg=datos; r=E.referencias(e,cfg,202002)
    assert r['adaptativa']==r['robusta']
    assert r['adaptativa']['fraccion']==P.fraccion_respaldo(e,cfg,202002)['fraccion']


def test_pesos_y_madurez(datos):
    e,cfg=datos; r=E.referencias(e,cfg,202004)
    assert r['adaptativa']['meses']==[202002,202001,201912]
    assert r['robusta']['pesos']==[.25,1.,1.]
    assert r['intermedia']==pytest.approx((r['adaptativa']['fraccion']+r['robusta']['fraccion'])/2)
    e.datos['etiquetas',202003,None]['clase_ternaria']='CONTINUA'
    assert E.referencias(e,cfg,202004)==r


def test_cero_historico(datos):
    e,cfg=datos
    for j in [201910,201911,201912]:
        e.datos['etiquetas',j,None]['clase_ternaria']='CONTINUA'
    d=E.decidir(e,cfg,202002,'promedio',stacking_activo=False)
    assert d['envios']==0


def test_cero_umbral_y_tope_sin_piso(datos):
    e,cfg=datos; e.datos['scores',202004,'promedio']['score']=.001
    cfg['envios_robustos']['politica_stacking']='tope_superior'
    d=E.decidir(e,cfg,202004,'promedio',stacking_activo=True,alerta_calidad=True)
    assert d['envios']==d['envios_umbral']==0


def test_tope_solo_alerta(datos):
    e,cfg=datos; cfg['envios_robustos']['politica_stacking']='tope_superior'
    a=E.decidir(e,cfg,202004,'promedio',stacking_activo=True)
    b=E.decidir(e,cfg,202004,'promedio',stacking_activo=True,alerta_calidad=True)
    assert a['envios']==a['envios_umbral']==100
    assert b['envios']<a['envios'] and b['estrategia']=='tope_superior_calidad'


def test_etiquetas_incompletas(datos):
    e,cfg=datos; e.datos['etiquetas',202002,None]=e.datos['etiquetas',202002,None].iloc[:-1]
    with pytest.raises(ValueError,match='etiquetas'):
        E.referencias(e,cfg,202004)


def test_desarrollo_explicito(datos):
    import json
    e,cfg=datos; ruta=P._ruta_meta(e,'promedio',202002)
    m=json.loads(ruta.read_text()); m['tipo']='desarrollo'; ruta.write_text(json.dumps(m))
    assert 202002 not in E.referencias(e,cfg,202004)['adaptativa']['meses']
    assert 202002 in E.referencias(e,cfg,202004,permitir_desarrollo=True)['adaptativa']['meses']


def test_cero_sin_suavizar():
    assert E._optimo(np.array([0.,-1.,-2.,-3.]),np.array([0.,.01,.02,.03]),3)==0.


def test_sin_historia(datos):
    e,cfg=datos
    d=e.leer('scores',202004,'promedio')
    P._guardar(e,cfg,'nuevo',202004,d[cfg['columnas']['id']],d['score'],dict(mes=202004,tipo='produccion',huella='nuevo'))
    r=E.decidir(e,cfg,202004,'nuevo',stacking_activo=True)
    assert r['sin_referencia'] and r['envios']==r['envios_umbral']
    with pytest.raises(RuntimeError,match='sin referencia'):
        E.decidir(e,cfg,202004,'nuevo',stacking_activo=False)
    r=E.decidir(e,cfg,202004,'nuevo',stacking_activo=False,ranking_referencia='promedio')
    assert r['referencia_proxy'] and not r['sin_referencia']
