import json
import numpy as np
import pytest

from churn4 import integracion as I, produccion as P, ciclo
from churn4.config import cargar
from test_stacking_general import caso  # noqa: F401


@pytest.fixture
def integrado(caso):
    e,cfg=caso
    cfg.update(cargar('config/envios_experimental.toml'))
    cfg.update(cargar('config/integracion_experimental.toml'))
    cfg['stacking_general']['modelos']=['v3','v4','v5']
    for j in e.meses('scores','v3'):
        P.promedio(e,cfg,j)
    return e,cfg


def test_opt_in_y_modelos(integrado):
    _,cfg=integrado
    assert not I.activo(cfg,201912)
    assert I.extras(cfg,201912)==[]
    assert I.extras(cfg,202001)==['v5']
    cfg['integracion']['activa']=False
    assert not I.activo(cfg,202005)


def test_arranque_proxy_y_stackings(integrado):
    e,cfg=integrado
    for j in [202001,202002,202003,202004,202005]:
        st=I.puntuar(e,cfg,j)
        d=I.decidir(e,cfg,j,st)
        if j<202005:
            assert d['scores']==I.NOMBRE and d['referencia_proxy']
            assert d['estrategia']=='general_respaldo_adaptativa'
        else:
            assert st['activo'] and d['scores']=='stacking_general_contemporaneo'
            assert d['referencias']['ranking_referencia']==I.NOMBRE
            assert d['referencia_proxy'] and not d['referencia_arranque']
        assert d['ultimo_target']['mes']<=j-2 if j%100>2 else True
        assert I.decidir(e,cfg,j,I.puntuar(e,cfg,j))==d


def test_futuro_no_influye(integrado):
    e,cfg=integrado
    d=I.decidir(e,cfg,202001,I.puntuar(e,cfg,202001))
    e.datos['etiquetas',202001,None]['clase_ternaria']='CONTINUA'
    assert I.decidir(e,cfg,202001,I.puntuar(e,cfg,202001))==d


def test_no_sobrescribe(integrado):
    e,cfg=integrado
    st=I.puntuar(e,cfg,202001)
    I.decidir(e,cfg,202001,st)
    cfg['envios_robustos']['peso_intermedia_robusta']=.2
    with pytest.raises(RuntimeError, match='Decisión incompatible'):
        I.decidir(e,cfg,202001,st)


def test_ciclo_entrega_y_legacy(integrado,monkeypatch,tmp_path):
    e,cfg=integrado
    monkeypatch.setattr(I,'verificar_config',lambda *a: None)
    monkeypatch.setattr(ciclo,'procesar_datos',lambda *a,**k: {'segundos':{'total':0}})
    monkeypatch.setattr(P,'desarrollo_listo',lambda *a: True)
    monkeypatch.setattr(P,'modelo_base',lambda *a: {'segundos':{}})
    from churn4 import modelos_extendidos as M
    monkeypatch.setattr(M,'modelo_base',lambda *a,**k: {'segundos':{}})
    from churn4 import dashboard
    monkeypatch.setattr(dashboard,'generar',lambda *a,**k: (_ for _ in ()).throw(RuntimeError('mock')))
    out=ciclo.ciclo_mensual(e,cfg,202001,tmp_path/'input.csv',tmp_path/'out',6)
    assert out['decision']['scores']==I.NOMBRE
    assert out['entrega']['enviar']==out['decision']['envios']
    assert (tmp_path/'out/churn_202001.csv').exists()


def test_dashboard_y_reporte_integrado(integrado,tmp_path):
    from churn4 import dashboard
    e,cfg=integrado
    for j in [202001,202002,202003,202004,202005]:
        I.decidir(e,cfg,j,I.puntuar(e,cfg,j))
        P.actualizar_reporte(e,cfg,j)
    ruta=dashboard.generar(e,cfg,tmp_path/'dashboard.html',hasta=202005)
    html=ruta.read_text()
    assert 'Política integrada y diagnóstico al decidir' in html
    assert 'Umbral robusto (sombra)' in html
    df=dashboard.metricas(e,cfg,hasta=202005)
    assert df.iloc[-1]['target_diagnosticado']==202003
    assert df.iloc[-1]['nivel_target']=='baja'
    assert df.iloc[-1]['peso_target']==.25
    assert df.iloc[-1]['ranking_referencia']==I.NOMBRE
    assert df['maduro'].sum()==3
    assert df.iloc[-1]['envios_stacking_robusto']>=0
    assert dashboard.metricas(e,cfg,hasta=202002)['mes'].max()==202002


def test_config_inmutable(integrado,monkeypatch):
    e,cfg=integrado
    from churn4 import modelos_extendidos as M
    monkeypatch.setattr(M,'cargar_spec',lambda cfg: {'ventana':6})
    monkeypatch.setattr(P,'elegido',lambda *a: {'trial':1})
    I.verificar_config(e,cfg)
    I.verificar_config(e,cfg)
    cfg['produccion']['semillas']+=1
    with pytest.raises(RuntimeError,match='Configuración integrada incompatible'):
        I.verificar_config(e,cfg)


def test_principal_configurable(integrado):
    e,cfg=integrado
    cfg['integracion']['stacking_principal']='temporal'
    st=I.puntuar(e,cfg,202005)
    assert st['principal']=='temporal'
    d=I.decidir(e,cfg,202005,st)
    assert d['scores']=='stacking_general_temporal'
    assert set(d['envios_stacking_sombra'])=={'contemporaneo','contemporaneo_robusto','robusto'}
    assert st['modos']['contemporaneo_robusto']['activo']
    meta=json.loads(P._ruta_meta(e,'stacking_general_contemporaneo_robusto',202005).read_text())
    assert meta['rezagos']==[] and meta['pesos_mes']['202003']==.25
    cfg['integracion']['stacking_principal']='robusto'
    with pytest.raises(ValueError): I.principal(cfg)
