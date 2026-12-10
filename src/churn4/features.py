"""Feature engineering por origen.

Una matriz de features del mes t construida "en el origen o" (t <= o) usa:
  - los datos tratados de t, t-1 y t-2 (cada uno tratado con el diagnóstico congelado de su propio mes);
  - la lista de descarte calculada con estadísticas de meses <= o (sin target);
  - para v4, el percentil dentro del mes de las variables de monto (regla por nombre, sin datos).
Lags y deltas se buscan por (cliente, mes calendario): si el cliente o el mes no existen, quedan NA.
Una variable anulada por rotura queda NA en su mes; como rezago de los meses siguientes se usa el último mes
válido (si no, NA), para que NA en un rezago no se confunda con "cliente nuevo".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendario as cal
from .almacen import Estado, FugaTemporal
from .config import huella


def tipo_por_nombre(variable: str) -> str:
    base = variable.removeprefix("Master_").removeprefix("Visa_")
    return {"m": "monto", "c": "cantidad", "f": "fecha", "F": "fecha", "t": "indicador"}.get(base[:1], "otro")


def lista_descarte(estado: Estado, cfg: dict, origen: int, variables: list[str]) -> dict:
    """Variables a descartar con la información disponible en `origen` (diagnósticos de meses <= origen).

    - sin información: constante en todos los meses limpios disponibles;
    - inestable: la mediana de |x| != 0 cambia más de `descarte_cambio_mediana` entre meses consecutivos en al
      menos `descarte_frac_pares` de los pares, con al menos `descarte_min_pares` pares."""
    fc = cfg["features"]
    vista = estado.vista(origen)
    meses = vista.meses("diagnostico")
    if not meses:
        return {"origen": origen, "meses": [], "descartadas": {}}
    d = pd.concat([vista.leer("diagnostico", m) for m in meses], ignore_index=True)
    col_mes = cfg["columnas"]["mes"]
    d = d[d["nivel"] != "confirmada"]
    out = {}
    for v, g in d.sort_values(col_mes).groupby("variable"):
        if v not in variables:
            continue
        if (g["n_distintos"] <= 1).all():
            out[v] = "sin_informacion"
            continue
        g = g[g["med_nz"].notna() & (g["med_nz"] > 0) & (g["p_cero_na"] <= 0.95)]
        if len(g) < 2:
            continue
        idx = g[col_mes].map(cal.a_indice).to_numpy()
        m = g["med_nz"].to_numpy(float)
        consecutivos = np.diff(idx) == 1
        cambio = (np.abs(np.diff(m)) / np.maximum(np.abs(m[:-1]), 1e-12))[consecutivos]
        if len(cambio) >= fc["descarte_min_pares"] and (cambio > fc["descarte_cambio_mediana"]).mean() >= \
                fc["descarte_frac_pares"]:
            out[v] = "inestable"
    return {"origen": origen, "meses": meses, "descartadas": out}


def _percentil_en_mes(x: pd.Series) -> pd.Series:
    """0 queda en 0, NA queda NA; positivos y negativos se rankean por separado (negativos con signo -)."""
    r = pd.Series(np.nan, index=x.index)
    pos, neg = x > 0, x < 0
    r[x == 0] = 0.0
    if pos.any():
        r[pos] = x[pos].rank(method="max", pct=True)
    if neg.any():
        r[neg] = -(-x[neg]).rank(method="max", pct=True)
    return r


def _mes_tratado(estado: Estado, cfg: dict, mes: int, variables: list[str], rankear: list[str]) -> pd.DataFrame | None:
    """Datos tratados de un mes (leídos con la vista de ese mismo mes) con el percentil aplicado."""
    col_id = cfg["columnas"]["id"]
    vista = estado.vista(mes)
    if not vista.existe("tratado", mes):
        return None
    df = vista.leer("tratado", mes, columnas=[col_id, *variables]).set_index(col_id)
    for v in rankear:
        df[v] = _percentil_en_mes(df[v])
    return df


def _anuladas(estado: Estado, mes: int) -> set[str]:
    """Variables que el detector anuló completas (na_mes) en ese mes, según su diagnóstico congelado."""
    vista = estado.vista(mes)
    if not vista.existe("diagnostico", mes):
        return set()
    d = vista.leer("diagnostico", mes)
    return set(d.loc[d["tratamiento"] == "na_mes", "variable"])


def _mes_para_rezago(estado: Estado, cfg: dict, mes: int, variables: list[str], rankear: list[str]):
    """Datos de un mes usado como rezago. Una variable anulada por rotura en ese mes toma el valor del último mes
    válido anterior (hasta `rezago_rotura_max_atras` meses), por cliente; si no hay, queda NA. Así NA en un rezago
    significa "no había dato" (cliente nuevo) y no "el mes estaba roto". Solo usa meses <= `mes`."""
    df = _mes_tratado(estado, cfg, mes, variables, rankear)
    if df is None:
        return None
    pendientes = [v for v in variables if v in _anuladas(estado, mes)]
    # Opción experimental: recuperar por cliente sin modificar los NA de variables sanas.
    # La opción vive en cfg["features"] para separar las huellas de matrices y scores.
    if cfg["features"].get("rezago_rotura_por_cliente", False):
        pendientes = [v for v in pendientes if df[v].isna().any()]
        for k in range(1, cfg["features"]["rezago_rotura_max_atras"] + 1):
            if not pendientes:
                break
            t = cal.sumar(mes, -k)
            previo = _mes_tratado(estado, cfg, t, pendientes,
                                  [v for v in rankear if v in pendientes])
            if previo is None:
                continue
            rotas_t = _anuladas(estado, t)
            for v in pendientes:
                if v not in rotas_t:
                    df[v] = df[v].fillna(previo[v].reindex(df.index))
            pendientes = [v for v in pendientes if df[v].isna().any()]
        return df
    t = mes
    for _ in range(cfg["features"]["rezago_rotura_max_atras"]):
        if not pendientes:
            break
        t = cal.sumar(t, -1)
        previo = _mes_tratado(estado, cfg, t, variables, rankear)
        if previo is None:
            break
        rotas_t = _anuladas(estado, t)
        validas = [v for v in pendientes if v not in rotas_t]
        if validas:
            df[validas] = previo[validas].reindex(df.index)
        pendientes = [v for v in pendientes if v in rotas_t]
    return df


def carpeta(cfg: dict, variante: str, origen: int) -> str:
    h = huella(cfg["features"], cfg["roturas"], variante)
    return f"{variante}_o{origen}_{h}"


def construir(estado: Estado, cfg: dict, variante: str, mes: int, origen: int, origen_decision: int,
              lista: dict | None = None) -> pd.DataFrame:
    """Features del mes `mes` con la lista de descarte del origen `origen`, para una decisión tomada en
    `origen_decision` (entrenar o puntuar). Exige mes <= origen_decision y origen <= origen_decision."""
    for que, t in (("features", mes), ("lista de descarte", origen)):
        if cal.a_indice(t) > cal.a_indice(origen_decision):
            raise FugaTemporal(f"{que} de {t} pedida en una decisión tomada en {origen_decision}")
    col_id, col_mes = cfg["columnas"]["id"], cfg["columnas"]["mes"]
    sub = carpeta(cfg, variante, origen)
    if estado.existe("features", mes, sub):
        return estado.leer("features", mes, sub)
    from .ingesta import leer_esquema
    esquema = leer_esquema(estado)
    lista = lista or lista_descarte(estado, cfg, origen, esquema)
    variables = [v for v in esquema if v not in lista["descartadas"]]
    rankear = [v for v in variables if tipo_por_nombre(v) == "monto"] if \
        cfg["features"]["variantes"][variante]["rankear"] else []
    if cfg["features"]["rotura_mes_actual"] == "ultimo_valido":
        base = _mes_para_rezago(estado, cfg, mes, variables, rankear)
    else:
        base = _mes_tratado(estado, cfg, mes, variables, rankear)
    if base is None:
        raise FileNotFoundError(f"no hay datos tratados de {mes}")
    cols = {v: base[v].astype("float32") for v in variables}
    for k in cfg["features"]["lags"]:
        previo = _mes_para_rezago(estado, cfg, cal.sumar(mes, -k), variables, rankear)
        prev = previo.reindex(base.index) if previo is not None else \
            pd.DataFrame(np.nan, index=base.index, columns=variables)
        for v in variables:
            cols[f"{v}_lag{k}"] = prev[v].astype("float32")
            cols[f"{v}_delta{k}"] = (base[v] - prev[v]).astype("float32")
    out = pd.DataFrame(cols, index=base.index).reset_index()
    out.insert(1, col_mes, np.int32(mes))
    estado.escribir_una_vez(out, "features", mes, sub)
    meta = estado.raiz / "features" / sub / "lista_descarte.json"
    if not meta.exists():
        import json
        meta.write_text(json.dumps({**lista, "rankeadas": rankear}, indent=1, ensure_ascii=False))
    return out
