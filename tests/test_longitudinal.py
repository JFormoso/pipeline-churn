import numpy as np
import pandas as pd
import pytest
from churn4 import longitudinal as L
from churn4.config import cargar


def calc(x, familia='montos', anulada=None, presente=None):
    x = np.array(x, dtype=float)
    if presente is None: presente = np.ones_like(x, bool)
    if anulada is None: anulada = np.zeros_like(x, bool)
    return L.estadisticas(x, presente, anulada, familia)


def test_pendiente_calendario_y_sd():
    s=calc([[np.nan, 10, np.nan, 6, np.nan, 2]])
    assert s['pendiente'][0] == pytest.approx(-2)
    assert s['media'][0] == 6
    assert s['sd'][0] == 4
    assert s['actual_menos_media'][0] == -4
    assert s['n_validos'][0] == 3
    assert s['media'].dtype == np.float32


def test_cero_real_y_na_sano():
    s=calc([[10, 0, np.nan, 0, 0, 0]], 'cantidades')
    assert s['n_validos'][0] == 5
    assert s['n_na_no_anulado'][0] == 1
    assert s['n_activos'][0] == 1
    assert s['meses_ultima_actividad_obs'][0] == 5
    assert s['actual_obs'][0] == 0


def test_rotura_no_se_imputa():
    s=calc([[10, 8, 6, 4, 2, 999]], anulada=np.array([[0,0,0,0,0,1]],bool))
    assert s['n_anulados'][0] == 1
    assert s['n_validos'][0] == 5
    assert s['media'][0] == 6
    assert np.isnan(s['actual_obs'][0])
    assert np.isnan(s['actual_menos_media'][0])


def test_sin_observaciones_y_una_observacion():
    s=calc([[np.nan]*6, [np.nan]*5+[0]], 'cantidades')
    assert np.isnan(s['media'][0]) and np.isnan(s['n_activos'][0])
    assert s['n_validos'][0] == 0
    assert s['n_validos'][1] == 1 and s['n_activos'][1] == 0
    assert np.isnan(s['pendiente']).all() and np.isnan(s['sd']).all()
    assert np.isnan(s['meses_ultima_actividad_obs']).all()


def test_transiciones_no_cruzan_huecos():
    s=calc([[1,0,np.nan,1,1,0]], 'indicadores')
    assert s['n_pares_validos'][0] == 3
    assert s['transiciones'][0] == 2


def test_seleccion():
    spec={'ventana':6,'montos':['m1','m2'],'cantidades':['c1'],'indicadores':[]}
    elegidas, ausentes=L.seleccionar(['m1','c1'],spec)
    assert elegidas['montos']==['m1'] and ausentes==['m2']
    spec['montos'].append('clase_ternaria')
    with pytest.raises(ValueError): L.seleccionar(['m1'],spec)


class Memoria:
    def __init__(self, tablas): self.tablas=tablas; self.lecturas=[]
    def vista(self, mes):
        outer=self
        class Vista:
            def existe(self,tipo,t):
                assert t <= mes
                return (tipo,t) in outer.tablas
            def leer(self,tipo,t,columnas=None):
                assert t <= mes
                outer.lecturas.append((tipo,t))
                d=outer.tablas[tipo,t]
                return d[columnas].copy() if columnas else d.copy()
        return Vista()


def test_panel_id_roturas_y_clientes_nuevos():
    tablas={}
    for m,ids,vals,trat in [(201901,[3,1],[0,10],'ninguno'),(201902,[1,3],[np.nan,0],'na_mes'),
                           (201903,[2,1,3],[0,np.nan,np.nan],'ceros_a_na')]:
        tablas['tratado',m]=pd.DataFrame({'numero_de_cliente':ids,'m1':vals})
        tablas['diagnostico',m]=pd.DataFrame({'variable':['m1'],'tratamiento':[trat]})
    tablas['crudo',201903]=pd.DataFrame({'numero_de_cliente':[1,3,2],'m1':[np.nan,0,0]})
    # El cero tratado de id 2 se marca como anulado aunque el dato de prueba no se haya corregido.
    tablas['tratado',201904]=pd.DataFrame({'numero_de_cliente':[1],'m1':[9999]})
    estado=Memoria(tablas)
    d=L.construir(estado,cargar(),201903,{'montos':['m1'],'cantidades':[],'indicadores':[]}).set_index('numero_de_cliente')
    assert list(d.index)==[2,1,3]
    assert d.loc[1,'long6__m1__media']==10
    assert d.loc[1,'long6__m1__n_na_no_anulado']==1
    assert d.loc[3,'long6__m1__n_anulados']==2
    assert d.loc[2,'long6_meses_cliente']==1
    assert d.loc[2,'long6__m1__n_validos']==0
    assert max(t for _,t in estado.lecturas)==201903
    assert not any(tipo=='etiquetas' for tipo,_ in estado.lecturas)
