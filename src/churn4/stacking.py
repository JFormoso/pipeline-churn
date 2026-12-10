"""Stacking logístico: regresión logística sobre los logits guardados de v3 y v4. Decide el envío con umbral.

Fila (cliente, mes j): logit de v3 y v4 en j y en j-1, j-2 (mes calendario). Un rezago faltante vale el logit
actual del cliente y se marca con un indicador (nadie se excluye, sin umbral de cobertura). Objetivo: BAJA+2.

Entrenamiento en m: hasta `max_meses` meses j <= m-2 (target maduro en m) con scores de producción de v3 y v4,
mínimo `min_meses` (activo en 201912 con producción desde 201908). Estandarización con las filas de
entrenamiento. Penalización L2 fija: lambda = `lambda_por_fila` x n (declarada a priori, sin búsqueda).
Sin meses suficientes no hay score y el envío usa el respaldo (promedio con corte por fracción).
Como el objetivo es BAJA+2 sin pesos, el score es una probabilidad de BAJA+2: se envía a quien tenga p >= 2,5%
(equilibrio 27.500 / 1.100.000).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import calendario as cal
from . import produccion as P
from .almacen import Estado

NOMBRE = "stacking_logistico"


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _score_prod(estado: Estado, base: str, mes: int, origen: int) -> pd.DataFrame | None:
    if cal.a_indice(mes) > cal.a_indice(origen):
        raise P.FugaTemporal(f"score de {mes} pedido en {origen}")
    ruta = P._ruta_meta(estado, base, mes)
    if not (ruta.exists() and estado.existe("scores", mes, base)):
        return None
    if json.loads(ruta.read_text()).get("tipo") != "produccion":
        return None
    return estado.leer("scores", mes, base)


def matriz(estado: Estado, cfg: dict, mes_fila: int, origen: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """X de las filas del mes `mes_fila` (todos los clientes con score de v3 y v4 en ese mes) e ids."""
    col_id = cfg["columnas"]["id"]
    rez = cfg["stacking"]["rezagos"]
    actual = {b: _score_prod(estado, b, mes_fila, origen) for b in P.BASES}
    if any(v is None for v in actual.values()):
        raise RuntimeError(f"faltan scores de producción de {mes_fila}")
    df = actual["v3"].rename(columns={"score": "v3"}).merge(actual["v4"].rename(columns={"score": "v4"}),
                                                            on=col_id, validate="one_to_one")
    cols, nombres = [], []
    for b in P.BASES:
        cols.append(_logit(df[b])); nombres.append(f"{b}_l0")
    for k in rez:
        for b in P.BASES:
            prev = _score_prod(estado, b, cal.sumar(mes_fila, -k), origen)
            v = df[[col_id]].merge(prev, on=col_id, how="left")["score"].to_numpy() if prev is not None \
                else np.full(len(df), np.nan)
            falta = np.isnan(v)
            lv = np.where(falta, _logit(df[b]), _logit(np.where(falta, 0.5, v)))
            cols.append(lv); nombres.append(f"{b}_l{k}")
        cols.append(falta.astype(float)); nombres.append(f"sin_l{k}")   # mismo patrón para v3 y v4
    return np.column_stack(cols), df[col_id].to_numpy(), nombres


def _ajustar(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 50) -> np.ndarray:
    """Logística con L2 (sin penalizar el intercepto) por Newton."""
    Z = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], lam); pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) + pen * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen)
        paso = np.linalg.solve(H, g)
        w -= paso
        if np.max(np.abs(paso)) < 1e-8:
            break
    return w


def meses_entrenamiento(estado: Estado, cfg: dict, mes: int) -> list[int]:
    s = cfg["stacking"]
    maduros = [j for j in estado.vista(mes).meses_etiquetados()
               if all(_score_prod(estado, b, j, mes) is not None for b in P.BASES)]
    return sorted(maduros, key=cal.a_indice)[-s["max_meses"]:]


def puntuar(estado: Estado, cfg: dict, mes: int) -> dict:
    s, col_id = cfg["stacking"], cfg["columnas"]["id"]
    meses = meses_entrenamiento(estado, cfg, mes)
    if len(meses) < s["min_meses"]:
        return {"estrategia": NOMBRE, "activo": False, "meses": meses}
    meta = {"estrategia": NOMBRE, "mes": mes, "tipo": "produccion", "meses_entrenamiento": meses,
            "rezagos": s["rezagos"], "lambda_por_fila": s["lambda_por_fila"],
            "huella": P.huella(s, meses, [json.loads(P._ruta_meta(estado, b, j).read_text())["huella"]
                                         for b in P.BASES for j in [*meses, mes]])}
    if P._ya_hecho(estado, NOMBRE, mes, meta):
        return {"estrategia": NOMBRE, "activo": True, "reutilizado": True}
    Xs, ys = [], []
    for j in meses:
        X, ids, nombres = matriz(estado, cfg, j, mes)
        et = estado.vista(mes).etiquetas(j)[[col_id, "clase_ternaria"]]
        y = pd.DataFrame({col_id: ids}).merge(et, on=col_id, how="left")["clase_ternaria"].eq("BAJA+2")
        Xs.append(X); ys.append(y.to_numpy(float))
    X, y = np.vstack(Xs), np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    lam = s["lambda_por_fila"] * len(y)
    w = _ajustar((X - mu) / sd, y, lam)
    Xm, ids, nombres = matriz(estado, cfg, mes, mes)
    z = w[0] + ((Xm - mu) / sd) @ w[1:]
    score = 1 / (1 + np.exp(-z))
    meta |= {"filas_entrenamiento": int(len(y)), "coeficientes": dict(zip(["intercepto", *nombres], w.tolist())),
             "lambda": lam}
    P._guardar(estado, cfg, NOMBRE, mes, ids, score, meta)
    return {"estrategia": NOMBRE, "activo": True, "reutilizado": False, "meses": meses}
