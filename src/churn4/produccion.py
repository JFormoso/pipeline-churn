"""Modelos base, promedio, decisión de envío, entrega y reporte.

Cada mes m (desde 201908):
  1. v3 y v4 se entrenan con la ventana m-7..m-2 (targets maduros en m) y la configuración fija de la búsqueda
     (`estado/hpo/<variante>/elegido.json`): hiperparámetros, opción de BAJA+1 y árboles. 2 semillas.
  2. El score de cada modelo se guarda una sola vez en `estado/scores/<modelo>/<m>.parquet` con su procedencia.
  3. Envío (decisión final):
       - stacking logístico activo -> se envía a quien tenga probabilidad de BAJA+2 >= 2,5% (equilibrio), salvo que
         esa cantidad quede fuera de la banda [tope_min, tope_max] x la cantidad de referencia del respaldo: en ese
         caso se envía la referencia, ordenando por el stacking (tope de envíos);
       - stacking inactivo (meses de arranque) -> respaldo: promedio de v3 y v4 con la fracción que maximiza la
         ganancia de los últimos 3 meses maduros (201905 y 201906 aportan scores de desarrollo).
  4. Entrega `output/churn_<m>.csv` y agrega al reporte los meses cuyo target maduró.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import calendario as cal
from . import modelos as M
from .almacen import Estado, FugaTemporal
from .config import huella

BASES = ("v3", "v4")


# --------------------------------------------------------------------------------------------------- config fija
def elegido(estado: Estado, variante: str, mes: int) -> dict:
    ruta = estado.raiz / "hpo" / variante / "elegido.json"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: corré la búsqueda (churn4 hpo) o importá los hiperparámetros "
                         f"(churn4 importar-hiperparametros)")
    e = json.loads(ruta.read_text())
    if cal.a_indice(e["disponible_desde"]) > cal.a_indice(mes):
        raise FugaTemporal(f"la configuración de {variante} está disponible desde {e['disponible_desde']}, "
                           f"no en {mes}")
    return e


def semillas(cfg: dict) -> list[int]:
    p = cfg["produccion"]
    return [p["semilla_base"] + 1000 * i for i in range(p["semillas"])]


def _procedencia(cfg: dict, variante: str, e: dict, meses_train: list[int], origen_lista: int, mes: int,
                 tipo: str) -> dict:
    return {"modelo": variante, "mes": mes, "tipo": tipo, "meses_entrenamiento": meses_train,
            "origen_lista": origen_lista, "origen_decision": mes, "trial_hpo": e["trial"], "params": e["params"],
            "opcion_baja1": e["opcion_baja1"], "arboles": e["arboles"], "semillas": semillas(cfg),
            "huella": huella(e["params"], e["opcion_baja1"], e["arboles"], semillas(cfg), meses_train,
                             origen_lista, cfg["features"], cfg["roturas"], cfg["lgbm_fijos"])}


def _ruta_meta(estado: Estado, modelo: str, mes: int):
    return estado.raiz / "scores" / modelo / f"{mes}.json"


def leer_scores(estado: Estado, modelo: str, mes: int) -> pd.DataFrame | None:
    return estado.leer("scores", mes, modelo) if estado.existe("scores", mes, modelo) else None


def _guardar(estado: Estado, cfg: dict, modelo: str, mes: int, ids, score, meta: dict) -> None:
    col_id = cfg["columnas"]["id"]
    df = pd.DataFrame({col_id: ids, "score": np.asarray(score, dtype=np.float64)})
    estado.escribir_una_vez(df, "scores", mes, modelo)
    _ruta_meta(estado, modelo, mes).write_text(json.dumps(meta, indent=1, default=float))


def _ya_hecho(estado: Estado, modelo: str, mes: int, meta: dict) -> bool:
    ruta = _ruta_meta(estado, modelo, mes)
    if not (ruta.exists() and estado.existe("scores", mes, modelo)):
        return False
    previa = json.loads(ruta.read_text())
    if previa.get("huella") != meta["huella"]:
        raise RuntimeError(f"scores de {modelo} {mes} ya guardados con otra procedencia "
                           f"({previa.get('huella')} vs {meta['huella']}); no se recalculan")
    return True


# --------------------------------------------------------------------------------------------- entrenamiento
def _entrenar_y_puntuar(cfg: dict, e: dict, Xtr, ytr, wtr, Xte, hilos: int | None) -> tuple[np.ndarray, dict]:
    import time
    import lightgbm as lgb
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, params={"max_bin": cfg["lgbm_fijos"]["max_bin"], "verbose": -1,
                                                     "feature_pre_filter": False})
    preds, seg = [], {"entrenar": 0.0, "predecir": 0.0}
    for s in semillas(cfg):
        t0 = time.perf_counter()
        b = lgb.train(M.params_lgbm(cfg, e["params"], len(ytr), s, hilos), dtr, num_boost_round=e["arboles"])
        t1 = time.perf_counter()
        preds.append(b.predict(Xte))
        seg["entrenar"] += t1 - t0
        seg["predecir"] += time.perf_counter() - t1
    return np.mean(preds, axis=0), {k: round(v, 2) for k, v in seg.items()}


def modelo_base(estado: Estado, cfg: dict, variante: str, mes: int, hilos: int | None = None, *, replay_historico=False) -> dict:
    """Entrena con la ventana de m y guarda el score de m (una vez)."""
    c = cfg["calendario"]
    e = elegido(estado, variante, mes)
    v = cal.verificar_ventana(mes, set(estado.vista(mes).meses_etiquetados()), c["ventana_desde"], c["ventana_hasta"])
    meses_train = v["efectivos"]
    if not meses_train:
        raise RuntimeError(f"{mes}: no hay meses de entrenamiento con target maduro")
    if replay_historico:
        from .stacking_general import replay_admitido
        if not replay_admitido(cfg, mes) or not v["completa"] or hilos != cfg['integracion']['hilos']:
            raise ValueError('Replay histórico no autorizado o ventana/hilos incompatibles')
    meta = _procedencia(cfg, variante, e, meses_train, c["origen_listas_produccion"], mes,
                        "replay" if replay_historico else "produccion")
    if replay_historico:
        meta.update(huella=huella(meta['huella'], 'replay', hilos), definicion_experimental_hasta=201912, hilos=hilos)
    meta["ventana_completa"] = v["completa"]
    if _ya_hecho(estado, variante, mes, meta):
        return {"modelo": variante, "reutilizado": True, "segundos": {}}
    Xtr, ytr, wtr, *_ = M.matriz(estado, cfg, variante, meses_train, c["origen_listas_produccion"], mes, True,
                                 e["opcion_baja1"])
    Xte, _, _, _, ids, _, _ = M.matriz(estado, cfg, variante, [mes], c["origen_listas_produccion"], mes, False)
    score, seg = _entrenar_y_puntuar(cfg, e, Xtr, ytr, wtr, Xte, hilos)
    meta |= {"filas_entrenamiento": int(len(ytr)), "filas_puntuadas": int(len(ids)), "segundos": seg}
    _guardar(estado, cfg, variante, mes, ids, score, meta)
    return {"modelo": variante, "reutilizado": False, "segundos": seg, "filas_entrenamiento": int(len(ytr))}


def scores_desarrollo(estado: Estado, cfg: dict, variante: str, hilos: int | None = None) -> list[dict]:
    """Scores de 201905 y 201906 con la configuración elegida, entrenando con los folds de la búsqueda
    (información disponible en 201908). Solo los usa el corte del respaldo en los primeros meses."""
    h = cfg["hpo"]
    e = elegido(estado, variante, h["origen"])
    out = []
    for f in h["folds"]:
        val = f["validar"]
        meta = _procedencia(cfg, variante, e, f["entrenar"], val, val, "desarrollo")
        if _ya_hecho(estado, variante, val, meta):
            out.append({"mes": val, "reutilizado": True})
            continue
        Xtr, ytr, wtr, *_ = M.matriz(estado, cfg, variante, f["entrenar"], val, val, True, e["opcion_baja1"])
        Xte, _, _, _, ids, _, _ = M.matriz(estado, cfg, variante, [val], val, val, False)
        score, seg = _entrenar_y_puntuar(cfg, e, Xtr, ytr, wtr, Xte, hilos)
        meta |= {"filas_entrenamiento": int(len(ytr)), "filas_puntuadas": int(len(ids)), "segundos": seg}
        _guardar(estado, cfg, variante, val, ids, score, meta)
        out.append({"mes": val, "reutilizado": False, "segundos": seg})
    for f in h["folds"]:
        if all(estado.existe("scores", f["validar"], b) for b in BASES):
            promedio(estado, cfg, f["validar"])
    return out


def desarrollo_listo(estado: Estado, cfg: dict) -> bool:
    return all(estado.existe("scores", f["validar"], m) for f in cfg["hpo"]["folds"] for m in (*BASES, "promedio"))


def promedio(estado: Estado, cfg: dict, mes: int) -> None:
    col_id = cfg["columnas"]["id"]
    partes = [leer_scores(estado, b, mes) for b in BASES]
    if any(p is None for p in partes):
        raise RuntimeError(f"{mes}: faltan scores de v3 o v4 para el promedio")
    df = partes[0].rename(columns={"score": "s0"}).merge(partes[1].rename(columns={"score": "s1"}), on=col_id,
                                                          how="inner", validate="one_to_one")
    assert len(df) == len(partes[0]) == len(partes[1]), "v3 y v4 puntuaron clientes distintos"
    tipo = json.loads(_ruta_meta(estado, BASES[0], mes).read_text())["tipo"]
    meta = {"modelo": "promedio", "mes": mes, "tipo": tipo, "componentes": list(BASES),
            "huella": huella(*[json.loads(_ruta_meta(estado, b, mes).read_text())["huella"] for b in BASES])}
    if _ya_hecho(estado, "promedio", mes, meta):
        return
    _guardar(estado, cfg, "promedio", mes, df[col_id].to_numpy(), (df["s0"] + df["s1"]) / 2, meta)


# --------------------------------------------------------------------------- corte del respaldo (por fracción)
def _y_baja2(estado: Estado, cfg: dict, mes_eval: int, origen: int, sc: pd.DataFrame) -> np.ndarray:
    col_id = cfg["columnas"]["id"]
    et = estado.vista(origen).etiquetas(mes_eval)[[col_id, "clase_ternaria"]]
    d = sc.merge(et, on=col_id, how="left")
    return (d["clase_ternaria"] == "BAJA+2").to_numpy(np.int8)


def grilla(cfg: dict) -> np.ndarray:
    k = cfg["respaldo"]
    return np.arange(k["paso"], k["max_fraccion"] + k["paso"] / 2, k["paso"])


def fraccion_respaldo(estado: Estado, cfg: dict, mes: int) -> dict:
    """Fracción que maximiza la suma de las curvas de ganancia del promedio en los últimos meses maduros."""
    disponibles = [j for j in estado.meses("scores", "promedio") if cal.target_maduro(j, mes)]
    meses = sorted(disponibles, key=cal.a_indice)[-cfg["respaldo"]["meses"]:]
    if not meses:
        raise RuntimeError(f"{mes}: no hay meses maduros con scores del promedio (¿falta `desarrollo`?)")
    g, fr = cfg["ganancia"], grilla(cfg)
    total = np.zeros(len(fr))
    for j in meses:
        sc = leer_scores(estado, "promedio", j)
        curva = M.curva_ganancia(_y_baja2(estado, cfg, j, mes, sc), sc["score"].to_numpy(), g["acierto"], g["error"])
        k = np.clip(np.round(fr * len(curva)).astype(int), 1, len(curva))
        total += curva[k - 1]
    w = cfg["respaldo"]["suavizado_puntos"]
    suave = np.convolve(total, np.ones(w) / w, mode="same")
    return {"fraccion": float(fr[int(np.argmax(suave))]), "meses_usados": meses}


# ---------------------------------------------------------------------------------------------------- decisión
def _decision_stacking(estado: Estado, cfg: dict, mes: int, sc: pd.DataFrame) -> dict:
    """Umbral de probabilidad, con tope.

    Por qué el tope: el umbral de 2,5 % es el óptimo solo si la escala del stacking en el mes es la misma que en los
    meses con que se entrenó. Si el archivo del mes viene corrido (una rotura que el detector deja como "probable",
    un cambio de distribución, los meses "modificados" del aula), la escala se mueve y la cantidad de envíos se hunde
    o se dispara aunque el orden de los clientes siga siendo bueno: en v3, 202007 mandaba 1.225. La cantidad de
    referencia depende solo del orden: es la fracción del respaldo (la que maximizó la ganancia del promedio en los
    últimos meses maduros). Si el umbral da una cantidad dentro de [tope_min, tope_max] x referencia, manda el
    umbral, como antes; si no, se envía la referencia ordenando por el stacking y queda registrado."""
    e = cfg["entrega"]
    n_umbral = int((sc["score"] >= e["umbral"]).sum())
    ref = fraccion_respaldo(estado, cfg, mes)
    n_ref = max(1, int(round(ref["fraccion"] * len(sc))))
    d = {"mes": mes, "scores": "stacking_logistico", "umbral": e["umbral"], "clientes": int(len(sc)),
         "envios_umbral": n_umbral, "envios_referencia": n_ref, "fraccion_referencia": ref["fraccion"],
         "meses_referencia": ref["meses_usados"], "banda": [e["tope_min"], e["tope_max"]]}
    if e["tope_min"] * n_ref <= n_umbral <= e["tope_max"] * n_ref:
        return {**d, "estrategia": "stacking_umbral", "envios": n_umbral}
    # fuera de la banda: la escala del mes no es confiable, el orden sí
    estado.log_evento("tope_de_envios", {"mes": mes, "envios_umbral": n_umbral, "envios_referencia": n_ref})
    return {**d, "estrategia": "stacking_tope", "envios": n_ref}


def decidir_envio(estado: Estado, cfg: dict, mes: int) -> dict:
    """Stacking activo -> umbral con tope (ver `_decision_stacking`); si no, promedio con fracción. Se guarda una vez
    por mes."""
    ruta = estado.raiz / "decisiones" / f"{mes}.json"
    if estado.existe("scores", mes, "stacking_logistico"):
        d = _decision_stacking(estado, cfg, mes, leer_scores(estado, "stacking_logistico", mes))
    else:
        sc = leer_scores(estado, "promedio", mes)
        r = fraccion_respaldo(estado, cfg, mes)
        d = {"mes": mes, "estrategia": "respaldo_promedio_fraccion", "scores": "promedio", **r,
             "envios": int(round(r["fraccion"] * len(sc))), "clientes": int(len(sc))}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.exists():
        previa = json.loads(ruta.read_text())
        if (previa["estrategia"], previa["envios"]) != (d["estrategia"], d["envios"]):
            raise RuntimeError(f"la decisión de envío de {mes} ya existe y difiere: {previa} vs {d}")
        return previa
    ruta.write_text(json.dumps(d, indent=1))
    return d


# ---------------------------------------------------------------------------------------------------- entrega
def _enviados(sc: pd.DataFrame, d: dict) -> np.ndarray:
    orden = np.argsort(-sc["score"].to_numpy(), kind="stable")
    enviar = np.zeros(len(sc), np.int8)
    enviar[orden[:d["envios"]]] = 1
    return enviar


def entregar(estado: Estado, cfg: dict, mes: int, carpeta_salida) -> dict:
    col_id = cfg["columnas"]["id"]
    d = json.loads((estado.raiz / "decisiones" / f"{mes}.json").read_text())
    sc = leer_scores(estado, d["scores"], mes)
    out = pd.DataFrame({col_id: sc[col_id], "probabilidad": sc["score"].round(8), "enviar": _enviados(sc, d)})
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta = carpeta_salida / f"churn_{mes}.csv"
    out.to_csv(ruta, index=False)
    return {"archivo": str(ruta), "clientes": int(len(out)), "enviar": int(out["enviar"].sum()),
            "estrategia": d["estrategia"]}


# ---------------------------------------------------------------------------------------------------- reporte
def evaluar_mes(estado: Estado, cfg: dict, j: int, origen: int) -> dict:
    g = cfg["ganancia"]
    d = json.loads((estado.raiz / "decisiones" / f"{j}.json").read_text())
    sc = leer_scores(estado, d["scores"], j)
    y2 = _y_baja2(estado, cfg, j, origen, sc)
    curva = M.curva_ganancia(y2, sc["score"].to_numpy(), g["acierto"], g["error"])
    k = d["envios"]
    return {"mes": j, "estrategia": d["estrategia"], "clientes": len(sc), "baja2": int(y2.sum()), "envios": k,
            "aciertos": int(y2[np.argsort(-sc["score"].to_numpy(), kind="stable")[:k]].sum()),
            "ganancia": float(curva[k - 1]) if k else 0.0,
            "ganancia_max_retro": max(0.0, float(curva.max())),
            "envios_max_retro": int(curva.argmax() + 1) if curva.max() > 0 else 0,
            "evaluado_en": origen}


def actualizar_reporte(estado: Estado, cfg: dict, mes: int) -> pd.DataFrame:
    ruta = estado.raiz / "reporte" / "ganancias.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    previo = pd.read_csv(ruta) if ruta.exists() else None
    hechos = set(previo["mes"].astype(int)) if previo is not None else set()
    decididos = sorted(int(p.stem) for p in (estado.raiz / "decisiones").glob("*.json"))
    nuevas = [evaluar_mes(estado, cfg, j, mes) for j in decididos
              if j not in hechos and cal.target_maduro(j, mes)]
    if nuevas:
        nuevas = pd.DataFrame(nuevas)
        previo = (pd.concat([previo, nuevas], ignore_index=True) if previo is not None else nuevas).sort_values("mes")
        previo.to_csv(ruta, index=False)
    return previo if previo is not None else pd.DataFrame()
