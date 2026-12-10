"""Recuperación opcional por cliente: solo valores anulados, hasta el límite calendario."""
import numpy as np
import pandas as pd
import pytest

from churn4 import features


def _panel(monkeypatch):
    def frame(ids, montos, cantidades):
        return pd.DataFrame({"mcuenta": montos, "ctrx": cantidades},
                            index=pd.Index(ids, name="numero_de_cliente"), dtype=float)
    datos = {
        201904: frame([1, 2, 4, 7], [100, 200, np.nan, 700], [1, 2, 3, 7]),
        201905: frame([1, 2, 3, 7], [120, np.nan, 0, 710], [1, 2, 3, 7]),
        201906: frame([1, 2, 3, 4, 5], [np.nan]*5, [np.nan, 2, 3, 4, 5]),
        201907: frame([1, 2, 3, 4, 5], [999]*5, [999]*5),
    }
    rotas = {201906: {"mcuenta"}}
    lecturas = []

    def leer(estado, cfg, mes, variables, rankear):
        lecturas.append(mes)
        assert mes <= 201906
        if mes not in datos:
            return None
        df = datos[mes][variables].copy()
        for v in rankear:
            df[v] = features._percentil_en_mes(df[v])
        return df

    monkeypatch.setattr(features, "_mes_tratado", leer)
    monkeypatch.setattr(features, "_anuladas", lambda estado, mes: rotas.get(mes, set()))
    return datos, rotas, lecturas


def _recuperar(activo=True, max_atras=2, rankear=()):
    cfg = {"features": {"rezago_rotura_max_atras": max_atras}}
    if activo:
        cfg["features"]["rezago_rotura_por_cliente"] = True
    return features._mes_para_rezago(None, cfg, 201906, ["mcuenta", "ctrx"], list(rankear))


def test_recupera_por_cliente_sin_alterar_sanas(monkeypatch):
    _, _, lecturas = _panel(monkeypatch)
    out = _recuperar()
    assert list(out.index) == [1, 2, 3, 4, 5]
    assert out.mcuenta.loc[1] == 120
    assert out.mcuenta.loc[2] == 200
    assert out.mcuenta.loc[3] == 0
    assert out.mcuenta.loc[[4, 5]].isna().all()
    assert np.isnan(out.ctrx.loc[1])  # NA legítimo no se imputa
    assert lecturas == [201906, 201905, 201904]


def test_compatibilidad_sin_opcion(monkeypatch):
    _panel(monkeypatch)
    out = _recuperar(activo=False)
    assert out.mcuenta.loc[1] == 120
    assert np.isnan(out.mcuenta.loc[2])


def test_respeta_limite(monkeypatch):
    _, _, lecturas = _panel(monkeypatch)
    assert np.isnan(_recuperar(max_atras=1).mcuenta.loc[2])
    assert lecturas == [201906, 201905]


def test_omite_otro_mes_roto(monkeypatch):
    _, rotas, _ = _panel(monkeypatch)
    rotas[201905] = {"mcuenta"}
    out = _recuperar()
    assert out.mcuenta.loc[1] == 100
    assert out.mcuenta.loc[2] == 200
    assert np.isnan(out.mcuenta.loc[3])


def test_mes_ausente(monkeypatch):
    datos, _, _ = _panel(monkeypatch)
    del datos[201905]
    assert _recuperar().mcuenta.loc[2] == 200


def test_percentil_del_mes_de_origen(monkeypatch):
    _panel(monkeypatch)
    out = _recuperar(rankear=["mcuenta"])
    assert out.mcuenta.loc[1] == pytest.approx(.5)
    assert out.mcuenta.loc[2] == pytest.approx(2/3)
    assert out.mcuenta.loc[3] == 0


def test_huella_separa_features():
    cfg = {"features": {"rezago_rotura_max_atras": 2}, "roturas": {}}
    anterior = features.carpeta(cfg, "v3", 201908)
    cfg["features"]["rezago_rotura_por_cliente"] = True
    assert features.carpeta(cfg, "v3", 201908) != anterior
