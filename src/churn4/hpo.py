"""Búsqueda única de hiperparámetros (alternativa C), con la información disponible al ingresar 201908.

Folds (config [hpo].folds): entrenar ene-mar → validar may; entrenar ene-abr → validar jun (2019).
En cada fold, la decisión se toma en el mes de validación v: features con la lista de descarte del origen v,
targets de entrenamiento maduros en v, target de validación maduro en el origen de la búsqueda (201908).
El objetivo es la ganancia suavizada contra BAJA+2, sumada en los folds, con la curva media de varias semillas.
La cantidad de árboles sale del máximo de la curva media suavizada (una sola cantidad para todos los folds).

Salida en <estado>/hpo/<variante>/: trials.csv (cada configuración, ganancia por fold y semilla, tiempos) y
elegido.json (configuración, meses usados, semillas, disponible desde).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendario as cal
from . import modelos as M
from .almacen import Estado


def verificar_folds(cfg: dict) -> None:
    h = cfg["hpo"]
    for f in h["folds"]:
        v = f["validar"]
        assert all(cal.target_maduro(j, v) for j in f["entrenar"]), f
        assert cal.target_maduro(v, h["origen"]), f"el target de {v} no está maduro en {h['origen']}"


def preparar_folds(estado: Estado, cfg: dict, variante: str, opcion_baja1: str) -> list[dict]:
    h = cfg["hpo"]
    verificar_folds(cfg)
    folds = []
    for f in h["folds"]:
        v = f["validar"]
        Xtr, ytr, wtr, _, _, _, nombres = M.matriz(estado, cfg, variante, f["entrenar"], v, v, True, opcion_baja1)
        # validación: todos los clientes del mes, evaluados contra BAJA+2 (target maduro en el origen de la búsqueda)
        Xva, _, _, clase, _, _, _ = M.matriz(estado, cfg, variante, [v], v, h["origen"], True, "negativo")
        folds.append(dict(validar=v, entrenar=f["entrenar"], Xtr=Xtr, ytr=ytr, wtr=wtr, Xva=Xva,
                          y2=(clase == "BAJA+2").astype(np.int8), n_train=len(ytr), nombres=nombres))
    return folds


def evaluar(cfg: dict, folds: list[dict], p: dict, semillas: list[int], hilos: int | None = None,
            max_rondas: int | None = None) -> dict:
    import lightgbm as lgb
    h, g = cfg["hpo"], cfg["ganancia"]
    max_rondas = max_rondas or h["max_rondas"]
    t0 = time.perf_counter()
    curvas = []   # (fold, semilla) -> ganancia suavizada por iteración
    for f in folds:
        ventana = M.ventana_suavizado(len(f["y2"]), h["ventana_ganancia_frac"])
        dtr = lgb.Dataset(f["Xtr"], f["ytr"], weight=f["wtr"], free_raw_data=False,
                          params={"max_bin": cfg["lgbm_fijos"]["max_bin"], "verbose": -1, "feature_pre_filter": False})
        dva = lgb.Dataset(f["Xva"], np.zeros(len(f["y2"])), reference=dtr)
        for s in semillas:
            hist = []

            def feval(pred, _d, hist=hist, f=f, ventana=ventana):
                gan, _ = M.ganancia_suavizada(M.curva_ganancia(f["y2"], pred, g["acierto"], g["error"]), ventana)
                hist.append(gan)
                return "ganancia", gan, True
            lgb.train(M.params_lgbm(cfg, p, f["n_train"], s, hilos), dtr, num_boost_round=max_rondas,
                      valid_sets=[dva], feval=feval,
                      callbacks=[lgb.early_stopping(h["paciencia"], verbose=False)])
            curvas.append((f["validar"], s, np.array(hist)))
    k = min(len(c) for _, _, c in curvas)
    por_fold = {}
    for v in {c[0] for c in curvas}:
        por_fold[v] = np.mean([c[:k] for vv, _, c in curvas if vv == v], axis=0)
    total = np.sum(list(por_fold.values()), axis=0)
    w = min(h["suavizado_arboles"], k)
    suave = np.convolve(total, np.ones(w) / w, mode="valid")
    it = int(np.argmax(suave)) + w // 2
    return {"arboles": it + 1, "ganancia_total": float(total[it]),
            **{f"gan_{v}": float(c[it]) for v, c in por_fold.items()},
            "gan_por_semilla": {f"{v}_{s}": float(c[min(it, len(c) - 1)]) for v, s, c in curvas},
            "segundos": round(time.perf_counter() - t0, 1)}


PARAMS_DEFAULT = dict(learning_rate=0.04, num_leaves=128, min_data_frac=0.001, feature_fraction=0.5,
                      bagging_fraction=0.8)


def elegir_baja1(estado: Estado, cfg: dict, variante: str, hilos: int | None = None) -> dict:
    """Etapa 1: compara las opciones de BAJA+1 con una configuración por defecto declarada (PARAMS_DEFAULT) y las
    semillas de la búsqueda. Elige la de mayor ganancia total; si otras quedan a menos de la tolerancia, prefiere
    la primera de la lista de config (negativo primero: mantiene el score como estimación de P(BAJA+2))."""
    h = cfg["hpo"]
    carpeta = estado.raiz / "hpo" / variante
    carpeta.mkdir(parents=True, exist_ok=True)
    semillas = [h["semilla_base"] + 1000 * i for i in range(h["semillas_por_trial"])]
    ruta = carpeta / "baja1.csv"
    filas = []
    if ruta.exists():                                  # retoma: conserva las opciones ya evaluadas con estas semillas
        previas = pd.read_csv(ruta)
        if previas.get("semillas", pd.Series(dtype=str)).astype(str).eq(json.dumps(semillas)).all():
            filas = previas.to_dict("records")
    hechas = {f["opcion_baja1"] for f in filas}
    for op in h["opciones_baja1"]:
        if op in hechas:
            continue
        r = evaluar(cfg, preparar_folds(estado, cfg, variante, op), PARAMS_DEFAULT, semillas, hilos)
        filas.append({"opcion_baja1": op, "semillas": json.dumps(semillas),
                      **{k: v for k, v in r.items() if k != "gan_por_semilla"},
                      "gan_por_semilla": json.dumps(r["gan_por_semilla"])})
        pd.DataFrame(filas).to_csv(carpeta / "baja1.csv", index=False)
    df = pd.DataFrame(filas).set_index("opcion_baja1").loc[h["opciones_baja1"]].reset_index()
    tol = h["tolerancia_ganancia"] * len(h["folds"])
    elegible = df[df["ganancia_total"] >= df["ganancia_total"].max() - tol]
    eleccion = elegible.iloc[0]["opcion_baja1"]
    out = {"opcion_baja1": eleccion, "params_default": PARAMS_DEFAULT, "semillas": semillas,
           "disponible_desde": h["origen"], "tabla": df.drop(columns="gan_por_semilla").to_dict("records")}
    (carpeta / "baja1_elegida.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def buscar(estado: Estado, cfg: dict, variante: str, trials: int, hilos: int | None = None,
           baja1_fija: str | None = None) -> pd.DataFrame:
    import optuna
    h = cfg["hpo"]
    carpeta = estado.raiz / "hpo" / variante
    carpeta.mkdir(parents=True, exist_ok=True)
    semillas = [h["semilla_base"] + 1000 * i for i in range(h["semillas_por_trial"])]
    cache: dict[str, list[dict]] = {}
    from .config import huella
    nombre = f"{variante}_{huella(h, cfg['features'], cfg['roturas'], baja1_fija or 'busca')}"
    estudio = optuna.create_study(direction="maximize", study_name=nombre,
                                  storage=f"sqlite:///{carpeta / 'optuna.db'}", load_if_exists=True,
                                  sampler=optuna.samplers.TPESampler(seed=h["semilla_base"], n_startup_trials=8))

    def objetivo(trial):
        p = dict(learning_rate=trial.suggest_float("learning_rate", *h["learning_rate"], log=True),
                 num_leaves=trial.suggest_int("num_leaves", *h["num_leaves"], log=True),
                 min_data_frac=trial.suggest_float("min_data_frac", *h["min_data_frac"], log=True),
                 feature_fraction=trial.suggest_float("feature_fraction", *h["feature_fraction"]),
                 bagging_fraction=trial.suggest_float("bagging_fraction", *h["bagging_fraction"]))
        op = baja1_fija or trial.suggest_categorical("opcion_baja1", h["opciones_baja1"])
        trial.set_user_attr("opcion_baja1", op)
        if op not in cache:
            cache.clear()                       # una opción en memoria a la vez
            cache[op] = preparar_folds(estado, cfg, variante, op)
        r = evaluar(cfg, cache[op], p, semillas, hilos)
        for k, v in r.items():
            trial.set_user_attr(k, v)
        return r["ganancia_total"]

    hechos = len([t for t in estudio.trials if t.state.name == "COMPLETE"])
    if trials > hechos:
        estudio.optimize(objetivo, n_trials=trials - hechos)
    filas = [dict(trial=t.number, **{k: v for k, v in t.params.items() if k != "opcion_baja1"}, **{k: v for k, v in t.user_attrs.items() if k != "gan_por_semilla"},
                  gan_por_semilla=json.dumps(t.user_attrs.get("gan_por_semilla")))
             for t in estudio.trials if t.state.name == "COMPLETE"]
    df = pd.DataFrame(filas).sort_values("ganancia_total", ascending=False)
    df.to_csv(carpeta / "trials.csv", index=False)
    empatadas = df[df["ganancia_total"] >= df["ganancia_total"].max() - h["tolerancia_ganancia"] * len(h["folds"])]
    e = empatadas.loc[empatadas["segundos"].idxmin()]
    elegido = {"variante": variante, "trial": int(e["trial"]),
               "params": {k: e[k] for k in ("learning_rate", "num_leaves", "min_data_frac", "feature_fraction",
                                            "bagging_fraction")},
               "opcion_baja1": e["opcion_baja1"], "arboles": int(e["arboles"]),
               "ganancia_validacion": {k: float(e[k]) for k in e.index if k.startswith("gan_") and k != "gan_por_semilla"},
               "semillas": semillas, "folds": h["folds"], "disponible_desde": h["origen"],
               "politica": f"la más rápida entre las que quedan a menos de {h['tolerancia_ganancia']:,} por fold de la mejor",
               "n_trials": int(len(df))}
    (carpeta / "elegido.json").write_text(json.dumps(elegido, indent=1, default=float))
    return df
