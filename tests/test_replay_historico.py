import json
import pytest
from churn4 import calendario as cal, produccion as P, integracion as I, stacking_general as S, envios_robustos as E
from churn4.almacen import FugaTemporal
from test_integracion import integrado  # noqa: F401
from test_stacking_general import caso  # noqa: F401
from test_modelos_extendidos import datos  # noqa: F401


def habilitar(cfg):
    cfg['integracion']['replay_historico']=True
    cfg['stacking_general']['desde_produccion']=201908
    cfg['integracion']['hilos']=6
    cfg['produccion']['semillas']=3


def test_historia_enero_y_ventana(integrado,monkeypatch):
    e,cfg=integrado
    habilitar(cfg)
    ele={'params':{},'arboles':4,'opcion_baja1':'positivo_0.5'}
    monkeypatch.setattr(P,'elegido',lambda *a: ele)
    for j in cal.rango(201908,201912):
        for b in ['v3','v4','v5']:
            p=P._ruta_meta(e,b,j); m=json.loads(p.read_text())
            m.update(ele,tipo='replay',meses_entrenamiento=cal.ventana_entrenamiento(j),
                     semillas=P.semillas(cfg),hilos=6,definicion_experimental_hasta=201912)
            p.write_text(json.dumps(m))
        I.promedio(e,cfg,j)
    assert not I.activo(cfg,201912) and I.activo(cfg,202001)
    for j in cal.rango(202001,202005):
        st=I.puntuar(e,cfg,j)
        assert st['activo']
        assert st['modos']['contemporaneo']['meses']==cal.rango(max(201908,cal.sumar(j,-7)),cal.sumar(j,-2))
        d=I.decidir(e,cfg,j,st)
        assert d['scores']=='stacking_general_contemporaneo' and not d['referencia_arranque']
    p=P._ruta_meta(e,'v3',201912); m=json.loads(p.read_text()); m['semillas']=[1]; p.write_text(json.dumps(m))
    with pytest.raises(FugaTemporal,match='Replay incompatible'): S._meta(e,cfg,'v3',201912,202002)


def test_no_acepta_scores_viejos(integrado):
    e,cfg=integrado; habilitar(cfg)
    assert S.meses_entrenamiento(e,cfg,202001)==[]
    assert S._meta(e,cfg,'v3',201912,202001) is None


def test_replay_real_tres_semillas(datos):
    from churn4 import modelos_extendidos as M
    cfg,f,d=datos
    cfg['integracion']={}; cfg['stacking_general']={}; habilitar(cfg)
    for b in P.BASES: P.modelo_base(f,cfg,b,201908,6,replay_historico=True)
    M.modelo_base(f,f,cfg,'v5',201908,6,replay_historico=True)
    for b in ('v3','v4','v5'):
        m=S._meta(f,cfg,b,201908,201908)
        assert m['tipo']=='replay' and m['semillas']==P.semillas(cfg)
