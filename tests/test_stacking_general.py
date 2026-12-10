"""Pruebas con almacenamiento en memoria; mismas vistas temporales que Estado."""
import json

import numpy as np
import pandas as pd
import pytest

from churn4 import calendario as cal, prevalencia as pr, stacking_general as st
from churn4 import produccion as P
from churn4.almacen import Estado, FugaTemporal
from churn4.config import cargar


class EstadoMemoria(Estado):
    def __init__(self, raiz):
        super().__init__(raiz)
        self.datos = {}

    def meses(self, tipo, sub=None):
        return sorted(j for t,j,b in self.datos if (t,b)==(tipo,sub))

    def existe(self, tipo, mes, sub=None):
        return (tipo,mes,sub) in self.datos

    def leer(self, tipo, mes, sub=None, columnas=None):
        d = self.datos[tipo,mes,sub].copy()
        return d if columnas is None else d[columnas]

    def escribir_una_vez(self, df, tipo, mes, sub=None, forzar=False):
        k = tipo,mes,sub
        if k in self.datos:
            pd.testing.assert_frame_equal(df, self.datos[k])
        self.datos[k] = df.copy()
        self.ruta(tipo, mes, sub).parent.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def caso(tmp_path, cfg):
    cfg.update(cargar("config/stacking_experimental.toml"))
    cfg["stacking_general"]["modelos"] = ["v3", "v4", "v5", "v6b"]
    e = EstadoMemoria(tmp_path)
    col = cfg["columnas"]["id"]
    ids = np.arange(100)
    for j in cal.rango(201907, 202006):
        n = 1 if j in (202002,202003) else 10
        y = np.where(ids < n, "BAJA+2", np.where(ids==99,"BAJA+1","CONTINUA"))
        e.escribir_una_vez(pd.DataFrame({col:ids,"clase_ternaria":y,"madura_en":cal.sumar(j,2)}),"etiquetas",j)
        for k,b in enumerate(cfg["stacking_general"]["modelos"]):
            score = np.clip(.25 - .002 * ids + .001*k*np.sin(ids),.001,.99)
            meta = {"modelo":b,"mes":j,"tipo":"produccion","origen_decision":j,
                    "meses_entrenamiento":cal.ventana_entrenamiento(j,4,2),"huella":f"{b}{j}"}
            P._guardar(e,cfg,b,j,ids[::-1],score[::-1],meta)
    return e,cfg


def test_prevalencia_madura_y_ventana(caso):
    e,cfg = caso
    antes = pr.diagnosticar(e,cfg,202003)
    assert antes[-1]["mes"]==202001
    despues = pr.registrar(e,cfg,202005)
    assert despues[:len(antes)] == antes
    assert despues[-2]["nivel"] == "baja"
    assert despues[-2]["peso_robusto"] == .25
    assert despues[-1]["consecutivos"] == 2
    assert len(despues[-1]["meses_referencia"]) == 6
    assert pr.registrar(e,cfg,202005)==despues
    assert (e.raiz/"diagnostico/prevalencia/202005.json").exists()


def test_arranque_y_corte(caso):
    e,cfg = caso
    assert st.meses_entrenamiento(e,cfg,202004)==[202001,202002]
    assert not st.puntuar(e,cfg,202004)["activo"]
    assert st.meses_entrenamiento(e,cfg,202005)==[202001,202002,202003]
    assert st._meta(e,cfg,"v3",201912,202005) is None
    with pytest.raises(FugaTemporal):
        st._meta(e,cfg,"v3",202006,202005)


def test_rezagos_por_modelo(caso):
    e,cfg=caso
    d=e.datos["scores",202001,"v5"]
    e.datos["scores",202001,"v5"]=d.iloc[1:]
    X,ids,n=st.matriz(e,cfg,202002,202005)
    i=np.where(ids==99)[0][0]
    assert X[i,n.index("v5_sin_l1")]==1
    assert X[i,n.index("v3_sin_l1")]==0
    assert X[i,n.index("v5_l1")]==X[i,n.index("v5_l0")]
    assert (X[:,n.index("v6b_sin_l2")]==1).all()
    X,_,n=st.matriz(e,cfg,202002,202005,"contemporaneo")
    assert X.shape==(100,4)


def test_rechaza_cartera_distinta(caso):
    e,cfg=caso
    d=e.datos["scores",202005,"v5"]
    e.datos["scores",202005,"v5"]=d.iloc[1:]
    with pytest.raises(ValueError,match="carteras"):
        st.matriz(e,cfg,202005,202005)


def test_rechaza_procedencia_futura(caso):
    e,cfg=caso
    ruta=P._ruta_meta(e,"v3",202001)
    m=json.loads(ruta.read_text()); m["meses_entrenamiento"]=[201912]
    ruta.write_text(json.dumps(m))
    with pytest.raises(FugaTemporal):
        st.meses_entrenamiento(e,cfg,202005)


def test_excluye_desarrollo(caso):
    e,cfg=caso
    ruta=P._ruta_meta(e,"v3",202001)
    m=json.loads(ruta.read_text()); m["tipo"]="desarrollo"
    ruta.write_text(json.dumps(m))
    assert st.meses_entrenamiento(e,cfg,202005)==[202002,202003]


def test_ponderacion_y_normalizacion():
    X=np.zeros((100,2)); y=np.r_[np.ones(10),np.zeros(90)]
    pesos=np.r_[np.full(10,.25),np.ones(90)]
    w,_,_,lam=st.ajustar(X,y,pesos,1e-4)
    assert st._sigmoid(w[0])==pytest.approx(np.average(y,weights=pesos))
    w2,_,_,_=st.ajustar(X,y,pesos*3,1e-4)
    assert np.allclose(w,w2) and lam==.01


def test_tres_modos_y_reutilizacion(caso):
    e,cfg=caso
    for modo in ("contemporaneo","temporal","robusto"):
        res=st.puntuar(e,cfg,202005,modo)
        assert res["activo"] and not res["reutilizado"]
        nombre=res["estrategia"]
        df=e.leer("scores",202005,nombre)
        assert len(df)==100 and df.score.between(0,1).all()
        m=json.loads(P._ruta_meta(e,nombre,202005).read_text())
        assert m["pesos_mes"]["202002"]==(.25 if modo=="robusto" else 1.)
        assert m["filas_entrenamiento"]==300
        assert st.puntuar(e,cfg,202005,modo)["reutilizado"]
    a=e.leer("scores",202005,"stacking_general_temporal")
    b=e.leer("scores",202005,"stacking_general_robusto")
    assert not np.allclose(a.score,b.score)
    # Una modificación en el score fuente no puede reutilizar el artefacto.
    ruta=P._ruta_meta(e,"v3",202001)
    m=json.loads(ruta.read_text()); m["huella"]="otra"; ruta.write_text(json.dumps(m))
    with pytest.raises(RuntimeError,match="otra procedencia"):
        st.puntuar(e,cfg,202005)


def test_etiquetas_faltantes_no_son_negativas(caso):
    e,cfg=caso
    d=e.datos["etiquetas",202001,None]
    e.datos["etiquetas",202001,None]=d.iloc[1:]
    with pytest.raises(ValueError,match="etiquetas"):
        st.puntuar(e,cfg,202005)


def test_futuro_no_altera_diagnostico_ni_stacking(caso):
    e,cfg=caso
    a=pr.diagnosticar(e,cfg,202005)
    st.puntuar(e,cfg,202005,"robusto")
    e.datos["etiquetas",202004,None]["clase_ternaria"]="BAJA+2"
    e.datos["scores",202006,"v3"]["score"]=0.
    assert pr.diagnosticar(e,cfg,202005)==a
    assert st.puntuar(e,cfg,202005,"robusto")["reutilizado"]


def test_target_una_clase(caso):
    e,cfg=caso
    for j in [202001,202002,202003]:
        e.datos["etiquetas",j,None]["clase_ternaria"]="CONTINUA"
    res=st.puntuar(e,cfg,202005)
    assert not res["activo"] and res["motivo"]=="target_una_clase"


def test_prevalencia_alta_y_sin_referencia(caso):
    e,cfg=caso
    d=e.datos["etiquetas",202001,None]
    d.loc[:49,"clase_ternaria"]="BAJA+2"
    filas=pr.diagnosticar(e,cfg,202003)
    assert filas[0]["nivel"]=="sin_referencia" and filas[0]["peso_robusto"]==1
    assert filas[-1]["nivel"]=="alta" and filas[-1]["peso_robusto"]==.25


def test_robusto_igual_sin_anomalias(caso):
    e,cfg=caso
    for j in [202002,202003]:
        d=e.datos["etiquetas",j,None]
        d.loc[:9,"clase_ternaria"]="BAJA+2"
    st.puntuar(e,cfg,202005,"temporal")
    st.puntuar(e,cfg,202005,"robusto")
    pd.testing.assert_frame_equal(e.leer("scores",202005,"stacking_general_temporal"),
                                  e.leer("scores",202005,"stacking_general_robusto"))
