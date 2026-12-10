"""Pruebas de fuga temporal: perturbación del futuro, truncamiento, rezagos, inmutabilidad."""
import numpy as np
import pandas as pd
import pytest

from churn4 import calendario as cal
from churn4 import features, roturas
from churn4.almacen import ArtefactoInmutable, FugaTemporal

from conftest import correr, generar

MESES = cal.rango(201901, 201911)
CORTE = 201909   # todo lo de meses <= CORTE debe ser idéntico con o sin cambios posteriores


def _artefactos(estado, hasta):
    out = {}
    for tipo in ("crudo", "diagnostico", "tratado"):
        for m in estado.meses(tipo):
            if m <= hasta:
                out[(tipo, m)] = estado.leer(tipo, m)
    for m in estado.meses("etiquetas"):
        if cal.target_maduro(m, hasta):
            out[("etiquetas", m)] = estado.leer("etiquetas", m)
    for sub in sorted(p.name for p in (estado.raiz / "features").iterdir()):
        for m in estado.meses("features", sub):
            if m <= hasta:
                out[("features", sub, m)] = estado.leer("features", m, sub)
    return out


def _iguales(a, b):
    assert set(a) <= set(b), set(a) - set(b)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k], check_exact=True, obj=str(k))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    from conftest import config_prueba
    return correr(generar(MESES), tmp_path_factory.mktemp("base"), config_prueba())


def test_truncamiento(tmp_path, cfg, base):
    trunc = correr({m: d for m, d in generar(MESES).items() if m <= CORTE}, tmp_path, cfg)
    _iguales(_artefactos(trunc, CORTE), _artefactos(base, CORTE))


def test_perturbar_datos_y_presencia_futuros(tmp_path, cfg, base):
    datos = generar(MESES)
    for m in MESES:
        if m > CORTE:
            d = datos[m]
            d = d[d.numero_de_cliente % 3 != 0].copy()              # cambia quién está (y los targets)
            d["mcuenta"] = d["mcuenta"] * 1000                      # rotura futura
            d["ctrx"] = 0.0
            datos[m] = d
    pert = correr(datos, tmp_path, cfg)
    _iguales(_artefactos(pert, CORTE), _artefactos(base, CORTE))
    # el futuro sí cambió: la prueba no es trivial
    assert not base.leer("etiquetas", 201908).equals(pert.leer("etiquetas", 201908))
    assert not base.leer("diagnostico", 201911).equals(pert.leer("diagnostico", 201911))


def test_vista_no_expone_futuro(base):
    v = base.vista(201906)
    with pytest.raises(FugaTemporal):
        v.leer("crudo", 201907)
    with pytest.raises(FugaTemporal):
        v.etiquetas(201905)
    assert max(v.meses("tratado")) == 201906


def test_features_no_se_piden_desde_el_futuro(base, cfg):
    with pytest.raises(FugaTemporal):
        features.construir(base, cfg, "v3", 201909, 201908, origen_decision=201908)
    with pytest.raises(FugaTemporal):
        features.construir(base, cfg, "v3", 201905, 201906, origen_decision=201905)


def test_lags_por_mes_calendario(tmp_path, cfg):
    datos = generar(cal.rango(201901, 201908), n=400)
    cid = int(datos[201906].numero_de_cliente.iloc[10])
    datos[201907] = datos[201907][datos[201907].numero_de_cliente != cid]   # falta en m-1, está en m-2 y m
    if cid not in set(datos[201908].numero_de_cliente):
        fila = datos[201906][datos[201906].numero_de_cliente == cid].assign(foto_mes=201908)
        datos[201908] = pd.concat([datos[201908], fila]).sort_values("numero_de_cliente")
    estado = correr(datos, tmp_path, cfg)
    f = features.construir(estado, cfg, "v3", 201908, 201908, 201908).set_index("numero_de_cliente")
    assert np.isnan(f.loc[cid, "ctrx_lag1"])                                     # no toma la fila anterior
    assert f.loc[cid, "ctrx_lag2"] == np.float32(datos[201906].set_index("numero_de_cliente").loc[cid, "ctrx"])
    otro = int(datos[201908].numero_de_cliente.iloc[0])
    esperado = datos[201907].set_index("numero_de_cliente").loc[otro, "ctrx"]
    assert f.loc[otro, "ctrx_lag1"] == np.float32(esperado)
    assert f.loc[otro, "ctrx_delta1"] == pytest.approx(f.loc[otro, "ctrx"] - esperado, rel=1e-5)


def test_rotura_rezago_usa_ultimo_mes_valido(tmp_path, cfg):
    """Variable anulada en 201908: en 201909 su lag1 toma el valor de 201907 (último válido) y el delta1 se calcula
    contra ese valor; en el propio 201908 sigue NA. Un cliente sin 201907 queda NA (cliente nuevo)."""
    datos = generar(cal.rango(201901, 201909), n=800)
    datos[201908] = roturas.inyectar(datos[201908], "ctrx", "ceros_parcial")
    estado = correr(datos, tmp_path, cfg)
    assert estado.leer("diagnostico", 201908).set_index("variable").loc["ctrx", "tratamiento"] == "na_mes"
    f = features.construir(estado, cfg, "v3", 201909, 201908, 201909).set_index("numero_de_cliente")
    jul = datos[201907].set_index("numero_de_cliente")["ctrx"]
    comunes = f.index.intersection(jul.index)
    assert np.allclose(f.loc[comunes, "ctrx_lag1"], jul.loc[comunes].astype("float32"))
    assert np.allclose(f.loc[comunes, "ctrx_delta1"], f.loc[comunes, "ctrx"] - jul.loc[comunes].astype("float32"),
                       rtol=1e-5)
    nuevos = f.index.difference(jul.index)
    assert len(nuevos) and f.loc[nuevos, "ctrx_lag1"].isna().all()
    assert f.loc[comunes, "mcuenta_lag1"].notna().any()                           # las demás, del propio 201908
    # en el propio mes roto: el último valor válido (opción por defecto) o NA (opción "na")
    f8 = features.construir(estado, cfg, "v3", 201908, 201908, 201908).set_index("numero_de_cliente")
    c8 = f8.index.intersection(jul.index)
    assert np.allclose(f8.loc[c8, "ctrx"], jul.loc[c8].astype("float32"))
    assert (f8.loc[c8, "ctrx_delta1"] == 0).all() and f8.loc[f8.index.difference(jul.index), "ctrx"].isna().all()
    cfg_na = {**cfg, "features": {**cfg["features"], "rotura_mes_actual": "na"}}
    assert features.construir(estado, cfg_na, "v3", 201908, 201908, 201908)["ctrx"].isna().all()


def test_rotura_en_rezago_no_usa_el_futuro(tmp_path, cfg):
    """El relleno del rezago solo mira meses anteriores: un 201910 distinto no altera las features de 201909."""
    datos = generar(cal.rango(201901, 201910), n=600)
    datos[201908] = roturas.inyectar(datos[201908], "ctrx", "ceros_parcial")
    a = correr({m: d for m, d in datos.items() if m <= 201909}, tmp_path / "a", cfg)
    b = correr({**datos, 201910: datos[201910].assign(ctrx=99.0)}, tmp_path / "b", cfg)
    fa = features.construir(a, cfg, "v3", 201909, 201908, 201909)
    fb = features.construir(b, cfg, "v3", 201909, 201908, 201909)
    pd.testing.assert_frame_equal(fa, fb)


def test_v4_rankea_solo_montos(base, cfg):
    f = features.construir(base, cfg, "v4", 201908, 201908, 201908)
    pos = f["mcuenta"][f["mcuenta"] > 0]
    assert pos.max() <= 1.0 and pos.min() > 0
    assert f["ctrx"].max() > 1                                                    # cantidad sin rankear


def test_inmutabilidad(base, cfg):
    d = base.leer("diagnostico", 201905)
    assert base.escribir_una_vez(d, "diagnostico", 201905) == "sin_cambios"
    d2 = d.copy()
    d2.loc[0, "p_na"] = 0.123
    with pytest.raises(ArtefactoInmutable):
        base.escribir_una_vez(d2, "diagnostico", 201905)


def test_lista_descarte_solo_usa_meses_hasta_el_origen(base, cfg):
    from churn4.ingesta import leer_esquema
    l = features.lista_descarte(base, cfg, 201905, leer_esquema(base))
    assert max(l["meses"]) == 201905
