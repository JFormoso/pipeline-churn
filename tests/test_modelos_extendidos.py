import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from churn4 import calendario as cal, features, modelos_extendidos as E, produccion as P
from churn4.almacen import Estado, FugaTemporal
from churn4.config import cargar


@pytest.fixture
def datos(tmp_path, monkeypatch):
    # Mismo contrato de Estado y rutas; pickle sustituye Parquet en esta prueba.
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', lambda self, path, **kw: self.to_pickle(path))
    monkeypatch.setattr(pd, 'read_parquet', lambda path, columns=None, **kw: pd.read_pickle(path) if columns is None else pd.read_pickle(path)[columns])
    cfg = cargar(); cfg['produccion']['semillas'] = 1
    cfg['_ruta'] = str(tmp_path/'config.toml')
    (tmp_path/'longitudinal.toml').write_text('ventana=6\nmontos=["m1"]\ncantidades=[]\nindicadores=[]\n')
    fuente, destino = Estado(tmp_path/'fuente'), Estado(tmp_path/'destino')
    (fuente.raiz/'esquema'/'esquema.json').write_text(json.dumps({'variables':['m1']}))
    n=90; ids=np.arange(n); rng=np.random.default_rng(4)
    for mes in cal.rango(201901,202001):
        x=rng.normal(size=n)+ids/30
        d=pd.DataFrame({'numero_de_cliente':ids,'foto_mes':mes,'m1':x})
        fuente.escribir_una_vez(d,'tratado',mes)
        fuente.escribir_una_vez(pd.DataFrame({'variable':['m1'],'tratamiento':['ninguno']}),'diagnostico',mes)
        for base in ('v3','v4'):
            fuente.escribir_una_vez(d,'features',mes,features.carpeta(cfg,base,201908))
        # No se necesitan ni se guardan etiquetas posteriores a noviembre.
        if mes<=201911:
            clase=np.where(ids%9==0,'BAJA+2',np.where(ids%7==0,'BAJA+1','CONTINUA'))
            fuente.escribir_una_vez(pd.DataFrame({'numero_de_cliente':ids[::-1], 'clase_ternaria':clase[::-1], 'madura_en':cal.mes_madurez(mes)}),'etiquetas',mes)
    for base,op in [('v3','positivo_0.5'),('v4','positivo_0.25')]:
        p=fuente.raiz/'hpo'/base/'elegido.json'; p.parent.mkdir(parents=True)
        p.write_text(json.dumps({'disponible_desde':201908,'trial':1,'opcion_baja1':op,'arboles':4,'params':{'learning_rate':.1,'num_leaves':7,'min_data_frac':.01,'feature_fraction':.8,'bagging_fraction':.8}}))
    return cfg,fuente,destino


def test_ventanas_y_corte(datos):
    cfg,f,d=datos
    assert E.ventana(f,cfg,'v5',202001)==cal.rango(201906,201911)
    assert E.ventana(f,cfg,'v6b',202001)==cal.rango(201909,201911)
    with pytest.raises(FugaTemporal): E.modelo_base(f,d,cfg,'v5',201908)
    f.ruta('etiquetas',201910).unlink()
    with pytest.raises(RuntimeError,match='Ventana incompleta'): E.ventana(f,cfg,'v6b',202001)


def test_replay_real_y_reutilizacion(datos):
    cfg,f,d=datos
    for b in E.MODELOS:
        r=E.modelo_base(f,d,cfg,b,201908,2,retrospectivo=True)
        assert not r['reutilizado'] and r['n_features']>0
        meta=json.loads(P._ruta_meta(d,b,201908).read_text())
        assert meta['tipo']=='desarrollo' and meta['definicion_experimental_hasta']==201912
        assert meta['opcion_baja1']==('positivo_0.5' if b=='v5' else 'negativo')
        assert len(P.leer_scores(d,b,201908))==90
        assert E.modelo_base(f,d,cfg,b,201908,2,retrospectivo=True)['reutilizado']
        assert not f.existe('scores',201908,b)
        with pytest.raises(RuntimeError,match='otra procedencia'):
            E.modelo_base(f,d,cfg,b,201908,3,retrospectivo=True)


def test_produccion_y_madurez(datos):
    cfg,f,d=datos
    for b in E.MODELOS:
        r=E.modelo_base(f,d,cfg,b,202001,2)
        meta=json.loads(P._ruta_meta(d,b,202001).read_text())
        assert meta['tipo']=='produccion' and meta['origen_decision']==202001
        assert max(meta['meses_entrenamiento'])==201911
        assert r['filas_entrenamiento']==90*(6 if b=='v5' else 3)


def test_matrices_rechazan_futuro_y_etiqueta_incorrecta(datos):
    cfg,f,d=datos
    with pytest.raises(ValueError,match='futura'):
        E.matriz_v6(f,cfg,[201912],201908,202001,True)
    with pytest.raises(ValueError,match='futuro'):
        E.matriz_v5(f,d,cfg,'cache',[201912],201908,202001,True)
    et=f.leer('etiquetas',201911); et['madura_en']=202002
    f.escribir_una_vez(et,'etiquetas',201911,forzar=True)
    with pytest.raises(ValueError,match='madurez'):
        E.matriz_v6(f,cfg,[201911],201908,202001,True)


def test_v5_tres_semillas(datos):
    cfg,f,d=datos
    cfg['produccion']['semillas']=3
    E.modelo_base(f,d,cfg,'v5',201908,2,retrospectivo=True)
    meta=json.loads(P._ruta_meta(d,'v5',201908).read_text())
    assert meta['semillas']==[cfg['produccion']['semilla_base']+1000*i for i in range(3)]
    assert E.modelo_base(f,d,cfg,'v5',201908,2,retrospectivo=True)['reutilizado']
