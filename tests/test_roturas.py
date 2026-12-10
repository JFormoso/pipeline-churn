import numpy as np
import pytest

from churn4 import calendario as cal
from churn4 import roturas

from conftest import correr, generar

MESES = cal.rango(201901, 201908)
ROTO = 201907


def _diag(estado, mes):
    return estado.leer("diagnostico", mes).set_index("variable")


@pytest.fixture(scope="module")
def limpio(tmp_path_factory):
    from conftest import config_prueba
    return correr(generar(MESES), tmp_path_factory.mktemp("limpio"), config_prueba(), features=False)


def test_sin_falsas_alarmas_confirmadas_en_datos_limpios(limpio):
    for m in MESES:
        d = _diag(limpio, m)
        assert (d["nivel"] != "confirmada").all(), d[d["nivel"] == "confirmada"][["tipo"]]


def test_primeros_meses_sin_referencia(limpio):
    d = _diag(limpio, 201901)
    assert d["f_nz_a_cero"].isna().all()                    # no hay mes anterior
    assert set(d["tipo"]) <= {"referencia_insuficiente", ""}
    assert (d["n_ref"] == 0).all()
    assert (_diag(limpio, 201904)["n_ref"] == 3).all()


@pytest.mark.parametrize("var,tipo,esperado,tratamiento", [
    ("mcuenta", "ceros", "constante", "na_mes"),
    ("mcuenta", "na_total", "constante", "na_mes"),
    ("ctrx", "constante", "constante", "na_mes"),
    ("mcuenta", "ceros_parcial", "caida_a_cero", "na_mes"),
    ("mtarjeta", "na_parcial", "salto_na", "na_mes"),
    ("mcuenta", "escala_x1000", "escala", "reescalar"),
    ("Visa_msaldo", "escala_div100", "escala", "reescalar"),
    ("Visa_msaldo", "na_a_cero", "na_reemplazado_por_cero", "ceros_a_na"),
    ("mcuenta", "intercambio", "recodificacion", "na_mes"),
])
def test_detecta_rotura_sintetica(tmp_path, cfg, var, tipo, esperado, tratamiento):
    datos = generar(MESES)
    datos[ROTO] = roturas.inyectar(datos[ROTO], var, tipo, otra="ctrx")
    estado = correr(datos, tmp_path, cfg, features=False)
    d = _diag(estado, ROTO)
    assert d.loc[var, "nivel"] == "confirmada", d.loc[var, ["nivel", "tipo"]].to_dict()
    assert d.loc[var, "tipo"] == esperado
    assert d.loc[var, "tratamiento"] == tratamiento
    otras = d.drop(index=[var])
    assert (otras["nivel"] != "confirmada").all()
    tratado = estado.leer("tratado", ROTO).set_index("numero_de_cliente")[var]
    original = generar(MESES)[ROTO].set_index("numero_de_cliente")[var]
    if tratamiento == "reescalar":
        np.testing.assert_allclose(tratado.to_numpy(), original.to_numpy(), rtol=1e-9)
    if tratamiento == "ceros_a_na":
        assert tratado.isna().sum() == original.isna().sum()
    # el mes siguiente no queda marcado como roto por comparar contra el mes roto
    assert _diag(estado, 201908).loc[var, "nivel"] != "confirmada"


def test_ceros_a_na_respeta_ceros_legitimos(tmp_path, cfg):
    # mcuenta tiene 15% de ceros legítimos: un reemplazo de NA por ceros no puede separarse -> NA en el mes
    datos = generar(MESES)
    for m in MESES:
        datos[m].loc[datos[m].numero_de_cliente % 5 == 0, "mcuenta"] = np.nan
    datos[ROTO] = roturas.inyectar(datos[ROTO], "mcuenta", "na_a_cero")
    estado = correr(datos, tmp_path, cfg, features=False)
    d = _diag(estado, ROTO)
    assert d.loc["mcuenta", "tipo"] == "na_reemplazado_por_cero"
    assert d.loc["mcuenta", "tratamiento"] == "na_mes"


def test_rotura_temprana_es_probable_o_constante(tmp_path, cfg):
    datos = generar(MESES)
    datos[201903] = roturas.inyectar(datos[201903], "mcuenta", "escala_x1000")
    estado = correr(datos, tmp_path, cfg, features=False)
    d = _diag(estado, 201903)
    assert d.loc["mcuenta", "nivel"] == "probable"           # sin referencia suficiente no se trata
    assert d.loc["mcuenta", "tratamiento"] == "ninguno"


def test_drift_genuino_no_es_rotura(tmp_path, cfg):
    # todos los montos suben 60% (inflación/crisis): cambia la distribución, no la continuidad intra-cliente
    datos = generar(MESES)
    for v in ("mcuenta", "mtarjeta"):
        datos[ROTO][v] = datos[ROTO][v] * 1.6
    estado = correr(datos, tmp_path, cfg, features=False)
    d = _diag(estado, ROTO)
    assert (d.loc[["mcuenta", "mtarjeta"], "nivel"] != "confirmada").all()
    assert (d.loc[["mcuenta", "mtarjeta"], "tratamiento"] == "ninguno").all()


def test_variable_de_fecha_no_se_anula_por_regla_relativa(tmp_path, cfg):
    datos = generar(MESES)
    rng = np.random.default_rng(1)
    for m in MESES:
        datos[m]["Visa_fultimo_cierre"] = rng.integers(1, 30, len(datos[m])).astype(float)
    datos[ROTO] = roturas.inyectar(datos[ROTO], "Visa_fultimo_cierre", "ceros_parcial")
    estado = correr(datos, tmp_path, cfg, features=False)
    d = _diag(estado, ROTO)
    assert d.loc["Visa_fultimo_cierre", "nivel"] == "probable"
    assert d.loc["Visa_fultimo_cierre", "tipo"] == "caida_a_cero_fecha"
    assert d.loc["Visa_fultimo_cierre", "tratamiento"] == "ninguno"
