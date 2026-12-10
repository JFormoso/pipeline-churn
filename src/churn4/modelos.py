"""Matrices de entrenamiento, entrenamiento de LightGBM y curvas de ganancia.

Toda matriz se arma con una decisión fechada (`origen_decision`): las filas de entrenamiento solo pueden ser de
meses con target maduro en ese origen, y las features usan la lista de descarte del `origen_lista`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendario as cal
from . import features, target
from .almacen import Estado, FugaTemporal


def matriz(estado: Estado, cfg: dict, variante: str, meses: list[int], origen_lista: int, origen_decision: int,
           con_target: bool, opcion_baja1: str = "negativo"):
    """Devuelve (X float32, y o None, peso o None, clase o None, ids, meses_fila, nombres)."""
    col_id, col_mes = cfg["columnas"]["id"], cfg["columnas"]["mes"]
    vista = estado.vista(origen_decision)
    partes, clases = [], []
    for m in meses:
        f = features.construir(estado, cfg, variante, m, origen_lista, origen_decision)
        if con_target:
            et = vista.etiquetas(m)[[col_id, "clase_ternaria"]]       # lanza FugaTemporal si no maduró
            f = f.merge(et, on=col_id, how="inner")
            clases.append(f.pop("clase_ternaria"))
        partes.append(f)
    df = pd.concat(partes, ignore_index=True)
    nombres = [c for c in df.columns if c not in (col_id, col_mes)]
    ids, meses_fila = df[col_id].to_numpy(), df[col_mes].to_numpy()
    X = df[nombres].to_numpy(dtype=np.float32)
    if not con_target:
        return X, None, None, None, ids, meses_fila, nombres
    clase = pd.concat(clases, ignore_index=True)
    mask, y, w = target.binario(clase, opcion_baja1)
    return X[mask], y, w, clase.to_numpy()[mask], ids[mask], meses_fila[mask], nombres


def curva_ganancia(y_baja2: np.ndarray, score: np.ndarray, acierto: float, error: float) -> np.ndarray:
    """Ganancia acumulada al contactar a los N clientes de mayor score (posición i = primeros i+1)."""
    orden = np.argsort(-score, kind="stable")
    return np.cumsum(np.where(y_baja2[orden] == 1, acierto, error), dtype=np.float64)


def ganancia_suavizada(curva: np.ndarray, ventana: int) -> tuple[float, int]:
    """Máximo del promedio móvil centrado de la curva y la cantidad de envíos en su centro."""
    ventana = max(1, min(ventana, len(curva)))
    if ventana % 2 == 0:
        ventana -= 1
    acum = np.concatenate(([0.0], np.cumsum(curva)))
    suave = (acum[ventana:] - acum[:-ventana]) / ventana
    i = int(np.argmax(suave))
    return float(suave[i]), i + ventana // 2 + 1


def ventana_suavizado(n: int, frac: float) -> int:
    w = max(21, int(round(n * frac)))
    return w if w % 2 == 1 else w + 1


def params_lgbm(cfg: dict, p: dict, n_train: int, semilla: int, hilos: int | None = None) -> dict:
    out = dict(cfg["lgbm_fijos"])
    out.update(learning_rate=p["learning_rate"], num_leaves=int(p["num_leaves"]),
               min_data_in_leaf=max(20, int(round(p["min_data_frac"] * n_train))),
               feature_fraction=p["feature_fraction"], bagging_fraction=p["bagging_fraction"],
               seed=semilla, deterministic=True, force_row_wise=True)
    if hilos:
        out["num_threads"] = hilos
    return out
