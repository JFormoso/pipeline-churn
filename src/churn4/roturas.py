"""Detección y tratamiento de variables rotas en cada mes nuevo.

Para el mes m se calculan, por variable:
  señales poblacionales  (solo mes m): p_na, p_cero, p_cero_na, n_distintos, p_neg, med_nz (mediana |x| != 0)
  señales intra-cliente  (m contra m-1 TRATADO, mismos clientes): f_nz_a_cero, f_val_a_na, f_na_a_cero,
                          lr_med / lr_iqr (log10 del cociente |x_m| / |x_m-1|), spearman, psi
La referencia de cada señal es la mediana de los meses ANTERIORES a m donde la variable no tuvo rotura
confirmada (expansiva). Con menos de `min_meses_referencia` meses, las reglas relativas solo dan "probable".

Niveles:
  confirmada  regla sin referencia (faltante, no convertible, constante) o una señal poblacional y una
              intra-cliente que coinciden. Tratamiento: NA en el mes; reescalado si es un cambio de escala con
              evidencia fuerte; ceros a NA si es un reemplazo de NA por ceros y casi no hay ceros legítimos.
  probable    una sola señal, o referencia insuficiente. Se conserva el valor y se alerta.
  drift       PSI alto con continuidad intra-cliente. Se conserva y se reporta.
  ok
El diagnóstico de m se guarda una sola vez y no se revisa con meses posteriores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendario as cal
from .almacen import Estado

COLS_INTRA = ["den_nz", "f_nz_a_cero", "f_val_a_na", "den_na", "f_na_a_cero", "n_comp", "lr_med", "lr_iqr",
              "spearman", "psi"]
SENIALES_REF = ["p_na", "p_cero", "p_cero_na", "n_distintos", "p_neg", "med_nz",
                "f_nz_a_cero", "f_val_a_na", "f_na_a_cero", "spearman"]


# ---------------------------------------------------------------- señales

def senales_poblacionales(X: pd.DataFrame) -> pd.DataFrame:
    na = X.isna()
    cero = X.eq(0)
    absx = X.abs().where(~cero)
    return pd.DataFrame({
        "p_na": na.mean(),
        "p_cero": cero.mean(),
        "p_cero_na": (na | cero).mean(),
        "n_distintos": X.nunique(dropna=True).astype(float),
        "p_neg": X.lt(0).mean(),
        "med_nz": absx.median(),
    })


def _psi(prev: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    p_ok = prev[~np.isnan(prev)]
    if len(p_ok) < 20 or len(cur) == 0:
        return np.nan
    cortes = np.unique(np.quantile(p_ok, np.linspace(0, 1, bins + 1)[1:-1]))

    def prop(x):
        ok = x[~np.isnan(x)]
        c = np.bincount(np.searchsorted(cortes, ok, side="right"), minlength=len(cortes) + 1)
        return np.append(c, np.isnan(x).sum()) / max(len(x), 1)

    a, b = np.clip(prop(prev), 1e-4, None), np.clip(prop(cur), 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def senales_intra(cur: pd.DataFrame, prev: pd.DataFrame, min_den: int) -> pd.DataFrame:
    """cur y prev indexados por cliente, mismas columnas. prev es el mes anterior ya tratado."""
    comunes = cur.index.intersection(prev.index)
    A, B = cur.loc[comunes], prev.loc[comunes]
    filas = {}
    for v in cur.columns:
        a, b = A[v].to_numpy(), B[v].to_numpy()
        b_ok, a_ok = ~np.isnan(b), ~np.isnan(a)
        b_nz = b_ok & (b != 0)
        r = {}
        den = b_nz.sum()
        r["den_nz"] = den
        r["f_nz_a_cero"] = ((a == 0) & b_nz).sum() / den if den >= min_den else np.nan
        den = b_ok.sum()
        r["f_val_a_na"] = (~a_ok & b_ok).sum() / den if den >= min_den else np.nan
        den = (~b_ok).sum()
        r["den_na"] = den
        r["f_na_a_cero"] = ((a == 0) & ~b_ok).sum() / den if den >= min_den else np.nan
        ambos = b_nz & a_ok & (a != 0)
        r["n_comp"] = ambos.sum()
        if ambos.sum() >= min_den:
            lr = np.log10(np.abs(a[ambos]) / np.abs(b[ambos]))
            q1, q2, q3 = np.quantile(lr, [0.25, 0.5, 0.75])
            r["lr_med"], r["lr_iqr"] = q2, q3 - q1
        else:
            r["lr_med"] = r["lr_iqr"] = np.nan
        pares = a_ok & b_ok
        if pares.sum() >= min_den and np.unique(a[pares]).size > 1 and np.unique(b[pares]).size > 1:
            ra = pd.Series(a[pares]).rank().to_numpy()
            rb = pd.Series(b[pares]).rank().to_numpy()
            r["spearman"] = float(np.corrcoef(ra, rb)[0, 1])
        else:
            r["spearman"] = np.nan
        r["psi"] = _psi(prev[v].to_numpy(), cur[v].to_numpy())
        filas[v] = r
    return pd.DataFrame.from_dict(filas, orient="index")


# ---------------------------------------------------------------- referencia y reglas

def referencia(previos: list[pd.DataFrame], variables: list[str]) -> pd.DataFrame:
    """Mediana de cada señal en meses anteriores sin rotura confirmada; n_ref = meses limpios usados."""
    if not previos:
        ref = pd.DataFrame(index=variables, columns=[f"ref_{s}" for s in SENIALES_REF], dtype=float)
        ref["n_ref"] = 0
        return ref
    d = pd.concat(previos, ignore_index=False)
    d = d[d["nivel"] != "confirmada"]
    g = d.groupby(level=0)
    ref = g[SENIALES_REF].median().add_prefix("ref_")
    ref["n_ref"] = g.size()
    return ref.reindex(variables).fillna({"n_ref": 0})


def clasificar(s: pd.DataFrame, rc: dict, faltantes: list[str], no_conv: dict) -> pd.DataFrame:
    """s: señales + referencia por variable. Devuelve nivel, tipo, tratamiento y factor."""
    n = len(s)
    nivel = pd.Series("ok", index=s.index, dtype=object)
    tipo = pd.Series("", index=s.index, dtype=object)
    trat = pd.Series("ninguno", index=s.index, dtype=object)
    factor = pd.Series(1.0, index=s.index)
    con_ref = s["n_ref"] >= rc["min_meses_referencia"]

    def marcar(mask, niv, tip):
        mask = mask.fillna(False) & (nivel != "confirmada")
        if niv in ("probable", "drift"):
            mask &= nivel == "ok"
        nivel[mask] = niv
        tipo[mask] = tip

    # --- reglas sin referencia
    falt = s.index.isin(faltantes)
    marcar(pd.Series(falt, index=s.index), "confirmada", "columna_faltante")
    nc = s.index.map(lambda v: no_conv.get(v, 0.0) > rc["max_no_convertibles"])
    marcar(pd.Series(nc, index=s.index), "confirmada", "no_convertible")
    constante = s["n_distintos"] <= 1
    # constante en el mes: sin información dentro del mes; si históricamente también es constante, no es rotura
    tipica_constante = con_ref & (s["ref_n_distintos"] <= 1)
    marcar(constante & ~tipica_constante, "confirmada", "constante")

    # --- señales poblacionales (requieren referencia)
    P_ceros = con_ref & ((s["p_cero_na"] - s["ref_p_cero_na"]) >= rc["salto_ceros"])
    P_na = con_ref & ((s["p_na"] - s["ref_p_na"]) >= rc["salto_na"])
    P_na_cae = con_ref & (s["ref_p_na"] >= rc["min_na_referencia"]) & \
        (s["p_na"] <= rc["caida_na_relativa"] * s["ref_p_na"])
    lr_pob = np.log10(s["med_nz"] / s["ref_med_nz"].where(s["ref_med_nz"] > 0))
    P_escala = con_ref & (lr_pob.abs() >= rc["escala_log10"])
    P_signo = con_ref & ((s["p_neg"] - s["ref_p_neg"]).abs() >= rc["salto_negativos"])

    # --- señales intra-cliente (referencia para las de tasa; la de escala es absoluta)
    I_ceros = con_ref & ((s["f_nz_a_cero"] - s["ref_f_nz_a_cero"]) >= rc["salto_nz_a_cero"])
    I_na = con_ref & ((s["f_val_a_na"] - s["ref_f_val_a_na"]) >= rc["salto_valor_a_na"])
    I_na_cero = con_ref & ((s["f_na_a_cero"] - s["ref_f_na_a_cero"].fillna(0)) >= rc["salto_na_a_cero"])
    I_escala = s["lr_med"].abs() >= rc["escala_log10"]
    I_recod = con_ref & (s["ref_spearman"] >= rc["min_spearman_referencia"]) & \
        ((s["ref_spearman"] - s["spearman"]) >= rc["caida_spearman"])

    # --- confirmadas: una poblacional y una intra-cliente coinciden
    marcar(P_na_cae & I_na_cero, "confirmada", "na_reemplazado_por_cero")
    escala_limpia = s["lr_iqr"] <= rc["escala_iqr_max"]
    marcar(P_escala & I_escala & escala_limpia, "confirmada", "escala")
    marcar(P_escala & I_escala & ~escala_limpia, "confirmada", "recodificacion")
    marcar(P_ceros & I_ceros, "confirmada", "caida_a_cero")
    marcar(P_na & I_na, "confirmada", "salto_na")
    marcar(I_recod & ((s["psi"] >= rc["psi_corroboracion"]) | P_signo), "confirmada", "recodificacion")

    # --- variables de fecha relativa (días a la fecha de la foto): su nivel depende del calendario de cierres,
    # así que las reglas relativas no confirman; solo las absolutas (decidido con 201907, antes de la evaluación)
    if rc.get("fecha_solo_reglas_absolutas", False):
        from .features import tipo_por_nombre
        es_fecha = pd.Series([tipo_por_nombre(v) == "fecha" for v in s.index], index=s.index)
        relativa = (nivel == "confirmada") & ~tipo.isin(["columna_faltante", "no_convertible", "constante"])
        bajar = es_fecha & relativa
        nivel[bajar] = "probable"
        tipo[bajar] = tipo[bajar] + "_fecha"

    # --- probables: una sola señal
    for m, t in [(P_na_cae, "caida_na"), (I_na_cero, "na_a_cero_intra"), (P_escala, "escala_poblacional"),
                 (I_escala & ~con_ref, "escala_intra_sin_referencia"), (I_escala, "escala_intra"),
                 (P_ceros, "salto_ceros"), (I_ceros, "nz_a_cero_intra"), (P_na, "salto_na_pob"),
                 (I_na, "valor_a_na_intra"), (I_recod, "caida_spearman"), (P_signo, "signo")]:
        marcar(m, "probable", t)
    # referencia insuficiente: sin reglas relativas; se deja constancia
    sin_ref = ~con_ref & (nivel == "ok")
    tipo[sin_ref] = "referencia_insuficiente"

    # --- drift: cambio de distribución sin rotura
    marcar(s["psi"] >= rc["psi_drift"], "drift", "psi")

    # --- tratamientos de las confirmadas
    conf = nivel == "confirmada"
    trat[conf] = "na_mes"
    k = s["lr_med"].round()
    reescalable = conf & (tipo == "escala") & (s["n_comp"] >= rc["min_comparables_escala"]) & (k != 0) & \
        ((s["lr_med"] - k).abs() <= rc["escala_tolerancia"]) & (s["lr_iqr"] <= rc["escala_iqr_max"]) & \
        ((lr_pob - k).abs() <= rc["escala_consistencia_pob"])
    trat[reescalable.fillna(False)] = "reescalar"
    factor[reescalable.fillna(False)] = 10.0 ** (-k[reescalable.fillna(False)])
    ceros_a_na = conf & (tipo == "na_reemplazado_por_cero") & (s["ref_p_cero"] < rc["max_ceros_legitimos"])
    trat[ceros_a_na.fillna(False)] = "ceros_a_na"
    out = pd.DataFrame({"nivel": nivel, "tipo": tipo, "tratamiento": trat, "factor": factor,
                        "lr_pob": lr_pob})
    assert len(out) == n
    return out


def aplicar(X: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for v, r in diag[diag["tratamiento"] != "ninguno"].iterrows():
        if v not in X.columns:
            continue
        if r["tratamiento"] == "na_mes":
            X[v] = np.nan
        elif r["tratamiento"] == "reescalar":
            X[v] = X[v] * r["factor"]
        elif r["tratamiento"] == "ceros_a_na":
            X.loc[X[v] == 0, v] = np.nan
    return X


# ---------------------------------------------------------------- ciclo

def diagnosticar_y_tratar(estado: Estado, cfg: dict, mes: int, rep_ingesta: dict | None = None) -> pd.DataFrame:
    """Diagnostica el mes (solo con meses <= mes) y guarda diagnóstico y datos tratados. Idempotente."""
    col_id, col_mes = cfg["columnas"]["id"], cfg["columnas"]["mes"]
    rc = cfg["roturas"]
    if estado.existe("diagnostico", mes) and estado.existe("tratado", mes):
        return estado.leer("diagnostico", mes).set_index("variable")
    vista = estado.vista(mes)
    crudo = vista.leer("crudo", mes)
    variables = [c for c in crudo.columns if c not in (col_id, col_mes)]
    X = crudo.set_index(col_id)[variables]
    s = senales_poblacionales(X)
    previo = cal.sumar(mes, -1)
    if vista.existe("tratado", previo):
        prev = vista.leer("tratado", previo).set_index(col_id)[variables]
        s = s.join(senales_intra(X, prev, rc["min_denominador"]))
        # sin comparación intra-cliente contra un mes en que la variable se anuló por rotura
        dprev = vista.leer("diagnostico", previo).set_index("variable")
        anuladas = dprev.index[dprev["tratamiento"] == "na_mes"].intersection(s.index)
        s.loc[anuladas, COLS_INTRA] = np.nan
    else:
        for c in COLS_INTRA:
            s[c] = np.nan
    anteriores = [m for m in vista.meses("diagnostico") if m != mes]
    previos = [vista.leer("diagnostico", m).set_index("variable") for m in anteriores]
    s = s.join(referencia(previos, variables))
    rep_ingesta = rep_ingesta or {}
    s = s.join(clasificar(s, rc, rep_ingesta.get("faltantes", []), rep_ingesta.get("no_convertibles", {})))
    s.insert(0, col_mes, mes)
    diag = s.reset_index(names="variable")
    estado.escribir_una_vez(diag, "diagnostico", mes)
    tratado = aplicar(X, s).reset_index()
    tratado.insert(1, col_mes, mes)
    estado.escribir_una_vez(tratado[[col_id, col_mes, *variables]], "tratado", mes)
    return s


# ---------------------------------------------------------------- roturas sintéticas

TIPOS_SINTETICOS = ["ceros", "na_total", "constante", "na_parcial", "ceros_parcial", "escala_x1000",
                    "escala_div100", "na_a_cero", "intercambio"]


def inyectar(df: pd.DataFrame, var: str, tipo: str, otra: str | None = None, semilla: int = 0) -> pd.DataFrame:
    """Rompe la variable `var` de un mes (copia). La elección de clientes es determinística por semilla."""
    df = df.copy()
    x = df[var]
    rng = np.random.default_rng(semilla)
    if tipo == "ceros":
        df[var] = 0.0
    elif tipo == "na_total":
        df[var] = np.nan
    elif tipo == "constante":
        df[var] = 1.0
    elif tipo == "na_parcial":
        df.loc[rng.random(len(df)) < 0.6, var] = np.nan
    elif tipo == "ceros_parcial":
        df.loc[(rng.random(len(df)) < 0.5) & x.notna(), var] = 0.0
    elif tipo == "escala_x1000":
        df[var] = x * 1000
    elif tipo == "escala_div100":
        df[var] = x / 100
    elif tipo == "na_a_cero":
        df[var] = x.fillna(0.0)
    elif tipo == "intercambio":
        df[var] = df[otra].to_numpy()
    else:
        raise ValueError(tipo)
    return df
