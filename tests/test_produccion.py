"""Ciclo mensual completo: modelos base, stacking, decisión de envío, entrega y reporte (datos sintéticos)."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from churn4 import calendario as cal
from churn4 import ciclo, cli, produccion as P, stacking
from churn4.almacen import FugaTemporal

from conftest import config_prueba, correr, generar


def _elegido(estado, disponible=201908, cfg=None):
    cfg = cfg or config_prueba()
    for v in P.BASES:
        c = estado.raiz / "hpo" / v
        c.mkdir(parents=True, exist_ok=True)
        (c / "elegido.json").write_text(json.dumps({
            "variante": v, "trial": 0, "arboles": 15, "opcion_baja1": "positivo_0.5",
            "params": {"learning_rate": 0.1, "num_leaves": 8, "min_data_frac": 0.01, "feature_fraction": 0.8,
                       "bagging_fraction": 0.9}, "disponible_desde": disponible, "folds": cfg["hpo"]["folds"]}))


def _caminata(estado, cfg, raiz, meses):
    return [ciclo.ciclo_mensual(estado, cfg, m, raiz / "input" / f"{m}.csv", raiz / "output") for m in meses]


def _preparar(datos, raiz, cfg, hasta):
    estado = correr({m: d for m, d in datos.items() if m <= hasta}, raiz, cfg)
    _elegido(estado, cfg=cfg)
    res = _caminata(estado, cfg, raiz, cal.rango(201908, hasta))
    return estado, res


@pytest.fixture(scope="module")
def corrida(tmp_path_factory):
    cfg = config_prueba()
    raiz = tmp_path_factory.mktemp("cam")
    estado, res = _preparar(generar(cal.rango(201901, 202003), n=500), raiz, cfg, 202003)
    return estado, res, raiz, cfg


def test_ventana_y_procedencia(corrida):
    estado, _, _, _ = corrida
    meta = json.loads((estado.raiz / "scores" / "v3" / "201908.json").read_text())
    assert meta["meses_entrenamiento"] == cal.rango(201901, 201906) and meta["tipo"] == "produccion"
    assert len(meta["semillas"]) == 2
    meta = json.loads((estado.raiz / "scores" / "v4" / "202003.json").read_text())
    assert meta["meses_entrenamiento"] == cal.rango(201908, 202001)
    dev = json.loads((estado.raiz / "scores" / "v3" / "201906.json").read_text())
    assert dev["tipo"] == "desarrollo" and dev["meses_entrenamiento"] == cal.rango(201901, 201904)


def test_respaldo_hasta_que_se_activa_el_stacking(corrida):
    _, res, _, _ = corrida
    est = {r["mes"]: r["decision"]["estrategia"] for r in res}
    assert {m: e for m, e in est.items() if m <= 201911} == {m: "respaldo_promedio_fraccion"
                                                              for m in cal.rango(201908, 201911)}
    assert all(est[m] in ("stacking_umbral", "stacking_tope") for m in cal.rango(201912, 202003))
    usados = {r["mes"]: r["decision"]["meses_usados"] for r in res if r["mes"] <= 201911}
    assert usados == {201908: [201905, 201906], 201909: [201905, 201906],
                      201910: [201905, 201906, 201908], 201911: [201906, 201908, 201909]}


def test_stacking_ventana_y_rezagos(corrida):
    estado, _, _, cfg = corrida
    m = json.loads((estado.raiz / "scores" / "stacking_logistico" / "201912.json").read_text())
    assert m["meses_entrenamiento"] == [201908, 201909, 201910]
    assert abs(m["lambda"] - 1e-4 * m["filas_entrenamiento"]) < 1e-9
    X, ids, nombres = stacking.matriz(estado, cfg, 201908, 201912)    # 201906-07 sin scores de producción
    assert (X[:, nombres.index("sin_l1")] == 1).all()
    assert np.allclose(X[:, nombres.index("v3_l1")], X[:, nombres.index("v3_l0")])


def test_entrega_con_umbral(corrida):
    estado, res, raiz, cfg = corrida
    df = pd.read_csv(raiz / "output" / "churn_202003.csv")
    assert list(df.columns) == ["numero_de_cliente", "probabilidad", "enviar"]
    st = P.leer_scores(estado, "stacking_logistico", 202003)
    assert np.allclose(df["probabilidad"], st["score"].round(8)) and df["numero_de_cliente"].is_unique
    d = json.loads((estado.raiz / "decisiones" / "202003.json").read_text())
    if d["estrategia"] == "stacking_umbral":
        assert (df["enviar"] == (st["score"] >= cfg["entrega"]["umbral"]).astype(int)).all()
    else:                                                    # tope: los n de referencia con mayor probabilidad
        assert df["enviar"].sum() == d["envios_referencia"]
        assert df.loc[df["enviar"] == 1, "probabilidad"].min() >= df.loc[df["enviar"] == 0, "probabilidad"].max()


def _decision_de_nuevo(estado, cfg, mes, tmp_path, escala=None):
    """Copia el estado y vuelve a decidir el mes; con `escala`, multiplica antes la probabilidad del stacking
    (simula un mes cuyo archivo corre la escala de los scores sin cambiar el orden)."""
    copia = tmp_path / "estado"
    shutil.copytree(estado.raiz, copia)
    from churn4.almacen import Estado
    e = Estado(copia)
    (copia / "decisiones" / f"{mes}.json").unlink()
    if escala is not None:
        r = copia / "scores" / "stacking_logistico" / f"{mes}.parquet"
        sc = pd.read_parquet(r)
        sc.assign(score=sc["score"] * escala).to_parquet(r, index=False)
    return P.decidir_envio(e, cfg, mes)


def test_tope_respeta_la_banda(corrida, tmp_path):
    """Con la escala intacta, manda el umbral si su cantidad está dentro de la banda; si no, la referencia."""
    estado, _, _, cfg = corrida
    d = _decision_de_nuevo(estado, cfg, 202003, tmp_path)
    lo, hi = (k * d["envios_referencia"] for k in (cfg["entrega"]["tope_min"], cfg["entrega"]["tope_max"]))
    dentro = lo <= d["envios_umbral"] <= hi
    assert d["estrategia"] == ("stacking_umbral" if dentro else "stacking_tope")
    assert d["envios"] == (d["envios_umbral"] if dentro else d["envios_referencia"])


def test_tope_si_la_escala_se_hunde(corrida, tmp_path):
    """Si la probabilidad del mes cae 20 veces (lo que pasó con v3 en 202007), el umbral casi no envía: el tope
    manda la cantidad de referencia, que solo depende del orden, y queda en el log de eventos."""
    estado, _, _, cfg = corrida
    d = _decision_de_nuevo(estado, cfg, 202003, tmp_path, escala=0.05)
    assert d["envios_umbral"] < cfg["entrega"]["tope_min"] * d["envios_referencia"]
    assert d["estrategia"] == "stacking_tope" and d["envios"] == d["envios_referencia"]
    eventos = (tmp_path / "estado" / "logs" / "eventos.jsonl").read_text()
    assert '"tope_de_envios"' in eventos


def test_entrega_respaldo(corrida):
    estado, res, raiz, _ = corrida
    df = pd.read_csv(raiz / "output" / "churn_201909.csv")
    r = next(r for r in res if r["mes"] == 201909)
    assert df["enviar"].sum() == round(r["decision"]["fraccion"] * len(df))
    pr = P.leer_scores(estado, "promedio", 201909)
    v3, v4 = (P.leer_scores(estado, b, 201909) for b in P.BASES)
    assert np.allclose(pr["score"], (v3["score"] + v4["score"]) / 2)


def test_reporte_solo_meses_maduros(corrida):
    estado, _, _, _ = corrida
    rep = pd.read_csv(estado.raiz / "reporte" / "ganancias.csv")
    assert list(rep["mes"]) == cal.rango(201908, 202001)
    assert (rep["ganancia_max_retro"] >= rep["ganancia"]).all()
    assert rep.loc[rep.mes >= 201912, "estrategia"].isin(["stacking_umbral", "stacking_tope"]).all()


def test_reutiliza_y_no_recalcula(corrida):
    estado, _, raiz, cfg = corrida
    antes = P.leer_scores(estado, "v3", 202002)
    r = ciclo.ciclo_mensual(estado, cfg, 202002, raiz / "input" / "202002.csv", raiz / "output")
    assert all(r["modelos"][b]["reutilizado"] for b in P.BASES)
    pd.testing.assert_frame_equal(antes, P.leer_scores(estado, "v3", 202002))
    otro = {**cfg, "produccion": {**cfg["produccion"], "semilla_base": 1}}
    with pytest.raises(RuntimeError, match="otra procedencia"):
        P.modelo_base(estado, otro, "v3", 202002)


def test_nada_depende_del_futuro(tmp_path, cfg):
    """Scores, stacking y decisión de 201912 idénticos con datos hasta 201912 o hasta 202003 con el futuro
    perturbado (montos x7, transacciones en cero, la mitad de los clientes se va)."""
    datos = generar(cal.rango(201901, 202003), n=500)
    a, _ = _preparar(datos, tmp_path / "a", cfg, 201912)
    pert = {m: (d.assign(mcuenta=d["mcuenta"] * 7, ctrx=0.0) if m > 201912 else d) for m, d in datos.items()}
    pert[202002] = pert[202002].iloc[::2]
    b, _ = _preparar(pert, tmp_path / "b", cfg, 202003)
    for mod in ("v3", "v4", "promedio", "stacking_logistico"):
        pd.testing.assert_frame_equal(P.leer_scores(a, mod, 201912), P.leer_scores(b, mod, 201912))
    assert json.loads((a.raiz / "decisiones" / "201912.json").read_text()) == \
        json.loads((b.raiz / "decisiones" / "201912.json").read_text())


def test_configuracion_posterior_es_fuga(tmp_path, cfg):
    estado = correr(generar(cal.rango(201901, 201908), n=300), tmp_path, cfg)
    _elegido(estado, disponible=201909, cfg=cfg)
    with pytest.raises(FugaTemporal):
        P.modelo_base(estado, cfg, "v3", 201908)


def test_importar_hiperparametros(tmp_path, cfg):
    origen = tmp_path / "busqueda"
    for v in P.BASES:
        (origen / v).mkdir(parents=True)
        (origen / v / "elegido.json").write_text(json.dumps({"trial": 3, "opcion_baja1": "positivo_0.5",
                                                             "arboles": 100, "disponible_desde": 201908,
                                                             "folds": cfg["hpo"]["folds"]}))
    cli.main(["--raiz", str(tmp_path), "importar-hiperparametros", "--desde", str(origen)])
    assert (tmp_path / "estado" / "hpo" / "v4" / "elegido.json").exists()
    (origen / "v3" / "elegido.json").write_text(json.dumps({"disponible_desde": 201912}))
    with pytest.raises(SystemExit):
        cli.main(["--raiz", str(tmp_path), "importar-hiperparametros", "--desde", str(origen)])


def test_dashboard(corrida):
    from churn4 import dashboard
    estado, _, raiz, cfg = corrida
    ruta = dashboard.generar(estado, cfg, raiz / "output" / "dashboard.html")
    assert ruta.exists() and "<svg" in ruta.read_text()
    mon = pd.read_csv(raiz / "output" / "monitoreo.csv")
    assert list(mon["mes"]) == cal.rango(202001, 202003)                      # desde [dashboard].desde
    assert mon.loc[mon.mes == 202001, "maduro"].item() and not mon.loc[mon.mes == 202002, "maduro"].item()
    assert mon.loc[mon.mes == 202001, "auc_stacking_logistico"].between(0, 1).all()
    rep = pd.read_csv(estado.raiz / "reporte" / "ganancias.csv").set_index("mes")
    assert mon.set_index("mes").loc[202001, "ganancia"] == rep.loc[202001, "ganancia"]
    assert dashboard.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert mon.loc[mon.mes == 202002, "baja1_conocida"].item()                 # 202003 ya ingresado
    assert not mon.loc[mon.mes == 202003, "baja1_conocida"].item()
    assert "Óptima suavizada" in ruta.read_text() and "PSI máx. top-10" in ruta.read_text()


def test_tablero_por_mes_solo_con_lo_que_se_sabia(corrida):
    """El ciclo deja un tablero por mes que no se pisa. El de 202001 no ve meses posteriores: 202001 figura sin
    resultado (madura en 202003) y sin BAJA+1 conocida, aunque en el tablero final ya esté completo."""
    estado, _, raiz, cfg = corrida
    tableros = raiz / "output" / "tableros"
    assert all((tableros / f"dashboard_{m}.html").exists() for m in cal.rango(201908, 202003))
    foto = pd.read_csv(tableros / "monitoreo_202001.csv")
    assert list(foto["mes"]) == [202001]
    assert not foto["maduro"].item() and not foto["baja1_conocida"].item()
    assert "Foto al procesar ene 20" in (tableros / "dashboard_202001.html").read_text()
    final = pd.read_csv(raiz / "output" / "monitoreo.csv")                  # copia del último mes (202003)
    assert final.set_index("mes").loc[202001, "maduro"]
    # rehacer la foto por la línea de comandos da la misma tabla (salvo el tiempo del ciclo: dentro del ciclo el
    # tablero se escribe antes que el log de tiempos de ese mes)
    cli.main(["--raiz", str(raiz), "dashboard", "--mes", "202001"])
    pd.testing.assert_frame_equal(foto.drop(columns="segundos"),
                                  pd.read_csv(tableros / "monitoreo_202001.csv").drop(columns="segundos"))
