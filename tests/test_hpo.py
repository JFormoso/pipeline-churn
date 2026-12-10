import pytest

from churn4 import calendario as cal
from churn4 import hpo, modelos
from churn4.almacen import FugaTemporal

from conftest import correr, generar


def test_folds_respetan_madurez(cfg):
    hpo.verificar_folds(cfg)
    malo = {**cfg, "hpo": {**cfg["hpo"], "folds": [{"entrenar": [201901, 201902], "validar": 201907}]}}
    with pytest.raises(AssertionError):
        hpo.verificar_folds(malo)
    malo = {**cfg, "hpo": {**cfg["hpo"], "folds": [{"entrenar": [201901, 201902, 201903, 201904], "validar": 201905}]}}
    with pytest.raises(AssertionError):
        hpo.verificar_folds(malo)


def test_matriz_rechaza_targets_no_maduros(tmp_path, cfg):
    estado = correr(generar(cal.rango(201901, 201908), n=300), tmp_path, cfg, features=False)
    with pytest.raises(FugaTemporal):
        modelos.matriz(estado, cfg, "v3", [201904], 201905, 201905, True)
    X, y, w, clase, ids, meses, nombres = modelos.matriz(estado, cfg, "v3", [201903], 201905, 201905, True,
                                                         "excluido")
    assert (clase != "BAJA+1").all() and len(y) == len(X)


def test_busqueda_corre(tmp_path, cfg):
    estado = correr(generar(cal.rango(201901, 201908), n=600), tmp_path, cfg, features=False)
    cfg2 = {**cfg, "hpo": {**cfg["hpo"], "max_rondas": 30, "paciencia": 10, "semillas_por_trial": 1}}
    df = hpo.buscar(estado, cfg2, "v3", trials=2)
    assert len(df) == 2
    import json
    e = json.loads((estado.raiz / "hpo" / "v3" / "elegido.json").read_text())
    assert e["disponible_desde"] == 201908 and e["opcion_baja1"] in cfg["hpo"]["opciones_baja1"]


def test_dos_etapas(tmp_path, cfg):
    estado = correr(generar(cal.rango(201901, 201908), n=600), tmp_path, cfg, features=False)
    cfg2 = {**cfg, "hpo": {**cfg["hpo"], "max_rondas": 20, "paciencia": 5, "semillas_por_trial": 1,
                           "opciones_baja1": ["negativo", "positivo_0.5"]}}
    r = hpo.elegir_baja1(estado, cfg2, "v3")
    assert r["opcion_baja1"] in ("negativo", "positivo_0.5") and len(r["tabla"]) == 2
    import time
    t0 = time.perf_counter()
    r2 = hpo.elegir_baja1(estado, cfg2, "v3")                       # retoma: no vuelve a entrenar
    assert r2["opcion_baja1"] == r["opcion_baja1"] and time.perf_counter() - t0 < 1.0
    df = hpo.buscar(estado, cfg2, "v3", trials=2, baja1_fija=r["opcion_baja1"])
    assert (df["opcion_baja1"] == r["opcion_baja1"]).all()
