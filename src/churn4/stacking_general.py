"""Stacking experimental configurable. No modifica el ciclo ni las decisiones originales.

Solo admite scores de producción a partir de un corte explícito. Los tres modos
se guardan por separado; las probabilidades ponderadas no se presumen calibradas.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import calendario as cal, prevalencia
from . import produccion as P
from .almacen import FugaTemporal
from .config import huella

MODOS = {"contemporaneo", "temporal", "robusto", "contemporaneo_robusto"}
MODOS_ROBUSTOS = {"robusto", "contemporaneo_robusto"}


def replay_admitido(cfg, mes):
    """Warm-up retrospectivo explícito, nunca los scores de HPO o experimentos viejos."""
    return (cfg.get('integracion', {}).get('replay_historico', False) is True
            and cfg['stacking_general']['desde_produccion'] == 201908
            and 201908 <= mes <= 201912)


def _config(cfg, modo):
    s = cfg["stacking_general"]
    modelos = tuple(s["modelos"])
    if (modo not in MODOS or len(modelos) < 2 or len(set(modelos)) != len(modelos)
            or any(not b.isidentifier() for b in modelos)
            or not 1 <= s["min_meses"] <= s["max_meses"]
            or not np.isfinite(s["lambda_por_fila"]) or s["lambda_por_fila"] <= 0
            or any(type(k) is not int or k <= 0 for k in s["rezagos"])
            or len(set(s["rezagos"])) != len(s["rezagos"])):
        raise ValueError("configuración de stacking_general inválida")
    cal.a_indice(s["desde_produccion"])
    return s, modelos, [] if modo.startswith("contemporaneo") else s["rezagos"]


def _meta(estado, cfg, b, j, origen):
    if cal.diferencia(j, origen) > 0:
        raise FugaTemporal(f"score futuro: {j} en {origen}")
    if cal.diferencia(j, cfg["stacking_general"]["desde_produccion"]) < 0:
        return None
    ruta = P._ruta_meta(estado, b, j)
    existe = estado.existe("scores", j, b)
    if not ruta.exists() and not existe:
        return None
    if not ruta.exists() or not existe:
        raise RuntimeError(f"score incompleto: {b} {j}")
    m = json.loads(ruta.read_text())
    if replay_admitido(cfg, j):
        if m.get('tipo') != 'replay':
            return None
        if (m.get('semillas') != P.semillas(cfg) or m.get('hilos') != cfg['integracion']['hilos']
                or m.get('definicion_experimental_hasta') != 201912
                or m.get('meses_entrenamiento') != cal.ventana_entrenamiento(j)):
            raise FugaTemporal(f'Replay incompatible: {b} {j}')
        elegido = P.elegido(estado, 'v3' if b == 'v5' else b, j)
        if any(m.get(k) != elegido[k] for k in ('params','arboles','opcion_baja1')):
            raise FugaTemporal(f'Hiperparámetros incompatibles: {b} {j}')
    elif m.get("tipo") != "produccion" or (cfg.get('integracion', {}).get('replay_historico') and j < 202001):
        return None
    if (m.get("modelo") != b or m.get("mes") != j or m.get("origen_decision") != j
            or (m.get("origen_lista") is not None and cal.diferencia(m["origen_lista"], j) > 0)
            or not m.get("huella") or not m.get("meses_entrenamiento")
            or not all(cal.target_maduro(t, j) for t in m["meses_entrenamiento"])):
        raise FugaTemporal(f"procedencia inválida: {b} {j}")
    return m


def _leer(estado, cfg, b, j, origen):
    if _meta(estado, cfg, b, j, origen) is None:
        return None
    d = estado.leer("scores", j, b)
    col = cfg["columnas"]["id"]
    if (d.empty or d[col].isna().any() or not d[col].is_unique
            or not np.isfinite(d["score"]).all() or not d["score"].between(0, 1).all()):
        raise ValueError(f"scores inválidos: {b} {j}")
    return d.set_index(col)["score"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def matriz(estado, cfg, mes_fila, origen, modo="temporal"):
    _, modelos, rez = _config(cfg, modo)
    actual = {b: _leer(estado, cfg, b, mes_fila, origen) for b in modelos}
    if any(v is None for v in actual.values()):
        raise RuntimeError(f"faltan scores actuales de producción de {mes_fila}")
    ids = actual[modelos[0]].index
    for v in actual.values():
        if len(v) != len(ids) or not ids.isin(v.index).all():
            raise ValueError(f"carteras actuales distintas en {mes_fila}")
    l0 = {b: _logit(actual[b].reindex(ids)) for b in modelos}
    cols, nombres = list(l0.values()), [f"{b}_l0" for b in modelos]
    for k in rez:
        for b in modelos:
            prev = _leer(estado, cfg, b, cal.sumar(mes_fila, -k), origen)
            v = prev.reindex(ids).to_numpy() if prev is not None else np.full(len(ids), np.nan)
            falta = np.isnan(v)
            cols.extend([np.where(falta, l0[b], _logit(np.where(falta, 0.5, v))), falta.astype(float)])
            nombres.extend([f"{b}_l{k}", f"{b}_sin_l{k}"])
    return np.column_stack(cols), ids.to_numpy(), nombres


def meses_entrenamiento(estado, cfg, mes, modo="temporal"):
    s, modelos, _ = _config(cfg, modo)
    candidatos = [j for j in estado.vista(mes).meses_etiquetados()
                  if cal.diferencia(j, mes) <= -2
                  and cal.diferencia(j, s["desde_produccion"]) >= 0
                  and all(_meta(estado, cfg, b, j, mes) is not None for b in modelos)]
    return sorted(candidatos)[-s["max_meses"]:]


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def ajustar(X, y, pesos, lambda_por_fila):
    """Logística L2 ponderada, intercepto libre, pesos normalizados a n.

    Estandarización ponderada y Newton con descenso de objetivo.
    """
    X, y, a = np.asarray(X, float), np.asarray(y, float), np.asarray(pesos, float)
    if (not np.isfinite(X).all() or not np.isfinite(a).all() or (a <= 0).any()
            or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2):
        raise ValueError("datos inválidos o target de una sola clase")
    a = a / a.mean()
    mu = np.average(X, axis=0, weights=a)
    sd = np.sqrt(np.average((X - mu)**2, axis=0, weights=a))
    sd[sd < 1e-12] = 1.
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    lam = lambda_por_fila * len(y)
    pen = np.full(Z.shape[1], lam); pen[0] = 0.
    w = np.zeros(Z.shape[1])
    base = np.average(y, weights=a)
    w[0] = np.log(base / (1 - base))
    def objetivo(w):
        z = Z @ w
        return float(a @ (np.logaddexp(0., z) - y*z) + .5 * (pen*w) @ w)
    for _ in range(50):
        p = _sigmoid(Z @ w)
        g = Z.T @ (a * (p-y)) + pen*w
        H = Z.T @ (Z * (a*p*(1-p))[:, None]) + np.diag(pen)
        paso = np.linalg.solve(H, g)
        if np.max(np.abs(paso)) < 1e-8:
            return w, mu, sd, lam
        f = objetivo(w)
        escala = 1.
        while escala >= 2**-20:
            nuevo = w - escala*paso
            if objetivo(nuevo) <= f + 1e-10:
                w = nuevo
                break
            escala /= 2
        else:
            raise RuntimeError("stacking: no converge el descenso")
    raise RuntimeError("stacking: máximo de iteraciones alcanzado")


def puntuar(estado, cfg, mes, modo="temporal"):
    s, modelos, rez = _config(cfg, modo)
    nombre = f"stacking_general_{modo}"
    meses = meses_entrenamiento(estado, cfg, mes, modo)
    base = {"estrategia": nombre, "meses": meses}
    if len(meses) < s["min_meses"]:
        return {**base, "activo": False, "motivo": "meses_insuficientes"}
    diag = prevalencia.diagnosticar(estado, cfg, mes) if modo in MODOS_ROBUSTOS else []
    por_mes = {r["mes"]: r["peso_robusto"] for r in diag}
    pesos = {j: por_mes.get(j, 1.) for j in meses}
    # Registrar también los scores usados como rezagos (incluidos los ausentes).
    origenes = sorted({cal.sumar(j, -k) for j in [*meses, mes] for k in [0, *rez]})
    fuentes = [(b, j, _meta(estado, cfg, b, j, mes)) for b in modelos for j in origenes]
    firma = huella("stacking_general_v1", s, modo, meses, pesos, fuentes,
                   cfg.get("prevalencia") if modo in MODOS_ROBUSTOS else None)
    meta = {"estrategia": nombre, "mes": mes, "tipo": "produccion", "huella": firma,
            "modelos": list(modelos), "meses_entrenamiento": meses, "rezagos": rez,
            "pesos_mes": pesos, "desde_produccion": s["desde_produccion"],
            "fuentes": [{"modelo": b, "mes": j, "huella": m["huella"] if m else None, "tipo": m.get("tipo") if m else None} for b,j,m in fuentes]}
    if P._ya_hecho(estado, nombre, mes, meta):
        return {**base, "activo": True, "reutilizado": True}
    Xs, ys, ws = [], [], []
    col = cfg["columnas"]["id"]
    for j in meses:
        X, ids, nombres = matriz(estado, cfg, j, mes, modo)
        et = estado.vista(mes).etiquetas(j)
        if (et[col].isna().any() or not et[col].is_unique or len(et) != len(ids)
                or not et["clase_ternaria"].isin(prevalencia.CLASES).all()
                or not et["madura_en"].eq(cal.mes_madurez(j)).all()):
            raise ValueError(f"etiquetas inválidas: {j}")
        clases = et.set_index(col)["clase_ternaria"].reindex(ids)
        if clases.isna().any():
            raise ValueError(f"faltan etiquetas: {j}")
        Xs.append(X); ys.append(clases.eq("BAJA+2").to_numpy(float)); ws.append(np.full(len(ids), pesos[j]))
    X, y, a = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    if len(np.unique(y)) != 2:
        return {**base, "activo": False, "motivo": "target_una_clase"}
    w, mu, sd, lam = ajustar(X, y, a, s["lambda_por_fila"])
    Xm, ids, nombres_m = matriz(estado, cfg, mes, mes, modo)
    if nombres != nombres_m:
        raise RuntimeError("columnas incompatibles")
    score = _sigmoid(w[0] + ((Xm - mu) / sd) @ w[1:])
    meta.update(filas_entrenamiento=len(y), coeficientes=dict(zip(["intercepto", *nombres], w.tolist())),
                medias=dict(zip(nombres, mu.tolist())), desvios=dict(zip(nombres, sd.tolist())),
                lambda_=lam, prevalencia_train=float(y.mean()), prevalencia_ponderada=float(np.average(y, weights=a)))
    P._guardar(estado, cfg, nombre, mes, ids, score, meta)
    return {**base, "activo": True, "reutilizado": False}
