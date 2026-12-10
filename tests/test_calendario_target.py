import numpy as np
import pandas as pd
import pytest

from churn4 import calendario as cal
from churn4 import target
from churn4.almacen import Estado, FugaTemporal

from conftest import correr, generar

TABLA_JESI = {  # mes a predecir: (primer, último mes de entrenamiento)
    201911: (201904, 201909), 201912: (201905, 201910), 202001: (201906, 201911), 202002: (201907, 201912),
    202003: (201908, 202001), 202004: (201909, 202002), 202005: (201910, 202003), 202006: (201911, 202004),
    202007: (201912, 202005),
}


def test_ventana_seis_meses_calendario():
    for m in cal.rango(201908, 202009):
        v = cal.ventana_entrenamiento(m)
        assert len(v) == 6 and cal.diferencia(v[-1], v[0]) == 5
        assert v[-1] == cal.sumar(m, -2) and v[0] == cal.sumar(m, -7)
    for m, (a, b) in TABLA_JESI.items():
        v = cal.ventana_entrenamiento(m)
        assert (v[0], v[-1]) == (a, b)


def test_folds_alternativa_c():
    # entrenar ene-mar valida may; ene-abr valida jun: todos los targets maduros en 201908
    for train, valid in (([201901, 201902, 201903], 201905), ([201901, 201902, 201903, 201904], 201906)):
        assert all(cal.target_maduro(j, valid) for j in train)
        assert cal.target_maduro(valid, 201908)
    assert not cal.target_maduro(201907, 201908)


def test_ventana_no_sustituye_meses_faltantes():
    disp = set(cal.rango(201901, 201912)) - {201908}
    r = cal.verificar_ventana(202001, disp)
    assert r["faltan"] == [201908] and not r["completa"]
    assert 201908 not in r["efectivos"] and 201908 in r["ventana"] and len(r["efectivos"]) == 5


def test_target_presencia_sintetico():
    j = np.array([1, 2, 3, 4, 5])
    j1 = np.array([1, 3, 5, 9])      # 2 y 4 no están en j+1
    j2 = np.array([1, 4, 9])         # 3 y 5 no están en j+2; 4 vuelve en j+2
    assert target.construir(j, j1, j2).tolist() == ["CONTINUA", "BAJA+1", "BAJA+2", "BAJA+1", "BAJA+2"]


def test_target_solo_madura_con_m_mas_2(tmp_path, cfg):
    datos = generar(cal.rango(201901, 201906), n=300)
    estado = correr(datos, tmp_path, cfg, features=False)
    assert estado.meses("etiquetas") == cal.rango(201901, 201904)   # 201905 y 201906 desconocidos, no negativos
    et = estado.leer("etiquetas", 201904)
    assert (et["madura_en"] == 201906).all()
    v = estado.vista(201905)
    assert v.meses_etiquetados() == cal.rango(201901, 201903)
    with pytest.raises(FugaTemporal):
        v.etiquetas(201904)


def test_target_consistente_con_presencia(tmp_path, cfg):
    datos = generar(cal.rango(201901, 201905), n=400)
    estado = correr(datos, tmp_path, cfg, features=False)
    et = estado.leer("etiquetas", 201902).set_index("numero_de_cliente")["clase_ternaria"]
    s1, s2 = set(datos[201903].numero_de_cliente), set(datos[201904].numero_de_cliente)
    for i, c in et.items():
        esperado = "BAJA+1" if i not in s1 else ("BAJA+2" if i not in s2 else "CONTINUA")
        assert c == esperado


def test_binario_opciones_baja1():
    c = pd.Series(["CONTINUA", "BAJA+1", "BAJA+2", "BAJA+1"])
    m, y, w = target.binario(c, "negativo")
    assert m.all() and y.tolist() == [0, 0, 1, 0] and w.tolist() == [1, 1, 1, 1]
    m, y, w = target.binario(c, "excluido")
    assert m.tolist() == [True, False, True, False] and y.tolist() == [0, 1]
    m, y, w = target.binario(c, "positivo_0.5")
    assert y.tolist() == [0, 1, 1, 1] and w.tolist() == [1, 0.5, 1, 0.5]
