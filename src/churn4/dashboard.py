"""Dashboard de monitoreo: un HTML autocontenido generado solo con lo que ya está guardado en `estado/`.

Por mes (desde [dashboard].desde): clientes, envíos, estrategia del envío, ganancia realizada y máxima posible,
AUC contra BAJA+2 (stacking, promedio, v3, v4), tasas de BAJA+1 y BAJA+2, calidad de datos (roturas confirmadas,
probables y drift, PSI máximo de variables contra el mes anterior, columnas faltantes o no numéricas, PSI del score
entregado contra el mes anterior) y tiempos del ciclo. Los meses cuyo target todavía no maduró figuran como
pendientes. No entrena ni recalcula nada: se puede regenerar cuando se quiera.

Tablero por mes: con `hasta=<mes>` el tablero muestra solo lo que se sabía al procesar ese mes (decisiones, madurez
del target y BAJA+1 conocida hasta `hasta`), aunque `estado/` ya tenga meses posteriores. El ciclo mensual guarda
cada mes `output/tableros/dashboard_<mes>.html`, y `output/dashboard.html` es una copia del último.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendario as cal
from . import modelos as M
from .almacen import Estado

MODELOS_AUC = ("stacking_logistico", "promedio", "v3", "v4", "v5", "v6b", "promedio_general",
               "stacking_general_temporal", "stacking_general_robusto", "stacking_general_contemporaneo", "stacking_general_contemporaneo_robusto")
NOMBRE_ESTRATEGIA = {"stacking_umbral": "stacking (umbral 2,5 %)", "stacking_tope": "stacking (tope: referencia)",
                     "respaldo_promedio_fraccion": "promedio (respaldo)"}
MESES_ES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


# ------------------------------------------------------------------------------------------------- métricas
def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def psi(ref: np.ndarray, act: np.ndarray, bins: int = 10) -> float | None:
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    if len(ref) < 100 or len(act) < 100:
        return None
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    pr = np.bincount(np.searchsorted(cortes, ref, side="right"), minlength=len(cortes) + 1) / len(ref)
    pa = np.bincount(np.searchsorted(cortes, act, side="right"), minlength=len(cortes) + 1) / len(act)
    pr, pa = np.clip(pr, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pr) * np.log(pa / pr)))


def top_variables(estado: Estado, cfg: dict, mes: int, k: int = 10) -> list[str]:
    """Proxy de las variables principales sin modelos guardados: las k variables con mayor |AUC - 0,5| contra
    BAJA+2 en el último mes con target conocido al procesar `mes` (mes - 2). Solo usa información de ese momento."""
    j = cal.sumar(mes, -2)
    vista = estado.vista(mes)
    if not (vista.existe("etiquetas", j) and vista.existe("tratado", j)):
        return []
    col_id = cfg["columnas"]["id"]
    df = vista.leer("tratado", j).merge(vista.etiquetas(j)[[col_id, "clase_ternaria"]], on=col_id)
    y = (df.pop("clase_ternaria") == "BAJA+2").to_numpy()
    fuerza = {}
    for v in df.columns:
        if v in (col_id, cfg["columnas"]["mes"]):
            continue
        x = df[v].to_numpy(float)
        ok = ~np.isnan(x)
        if ok.sum() < 1000 or np.nanstd(x) == 0:
            continue
        a = auc(y[ok], x[ok])
        if a is not None:
            fuerza[v] = abs(a - 0.5)
    return sorted(fuerza, key=fuerza.get, reverse=True)[:k]


def _leer_json(ruta: Path) -> dict | None:
    return json.loads(ruta.read_text()) if ruta.exists() else None


def metricas(estado: Estado, cfg: dict, hasta: int | None = None) -> pd.DataFrame:
    """Una fila por mes decidido. `hasta`: mes de la foto; sin él, el último mes ingresado. Todo lo que se mira
    (decisiones, madurez, BAJA+1 conocida) se recorta a `hasta`, para que el tablero de un mes no use el futuro."""
    col_id, g = cfg["columnas"]["id"], cfg["ganancia"]
    ultimo = hasta or max(estado.meses("crudo"), key=cal.a_indice)
    crudos = {m for m in estado.meses("crudo") if cal.a_indice(m) <= cal.a_indice(ultimo)}
    vista = estado.vista(ultimo)
    decididos = sorted(m for m in (int(p.stem) for p in (estado.raiz / "decisiones").glob("*.json"))
                       if cal.a_indice(m) <= cal.a_indice(ultimo))
    filas = []
    for m in decididos:
        d = _leer_json(estado.raiz / "decisiones" / f"{m}.json")
        sc = estado.leer("scores", m, d["scores"])
        f = {"mes": m, "estrategia": d["estrategia"], "clientes": d["clientes"], "envios": d["envios"],
             "pct_envios": d["envios"] / d["clientes"], "prob_media": float(sc["score"].mean()),
             "maduro": cal.target_maduro(m, ultimo) and vista.existe("etiquetas", m),
             "baja1_conocida": cal.sumar(m, 1) in crudos,
             # tope de envíos: cuántos daba el umbral y cuántos la referencia (solo decisiones del stacking)
             "envios_umbral": d.get("envios_umbral"), "envios_referencia": d.get("envios_referencia")}
        if "huella_politica" in d:
            for clave, valor in d["envios_referencias"].items():
                f[f"envios_{clave}"] = valor
            for clave, valor in d["envios_stacking_sombra"].items():
                f[f"envios_stacking_{clave}"] = valor
            ultimo_target = d.get("ultimo_target") or {}
            f.update(stacking_principal=d.get("stacking_principal", "temporal"), ranking_referencia=d["referencias"]["ranking_referencia"],
                     referencia_proxy=d["referencia_proxy"], target_diagnosticado=ultimo_target.get("mes"),
                     nivel_target=ultimo_target.get("nivel"), ratio_target=ultimo_target.get("ratio"),
                     peso_target=ultimo_target.get("peso_robusto"))
        prev = cal.sumar(m, -1)
        dp = _leer_json(estado.raiz / "decisiones" / f"{prev}.json")
        if dp is not None and dp["scores"] == d["scores"]:
            f["psi_score"] = psi(estado.leer("scores", prev, dp["scores"])["score"].to_numpy(), sc["score"].to_numpy())
        if f["maduro"]:
            et = vista.etiquetas(m)[[col_id, "clase_ternaria"]]
            clase = sc[[col_id]].merge(et, on=col_id, how="left")["clase_ternaria"]
            y2 = (clase == "BAJA+2").to_numpy()
            curva = M.curva_ganancia(y2.astype(np.int8), sc["score"].to_numpy(), g["acierto"], g["error"])
            k = d["envios"]
            f |= {"baja2": int(y2.sum()), "tasa_baja2": float(y2.mean()), "tasa_baja1": float((clase == "BAJA+1").mean()),
                  "aciertos": int(y2[np.argsort(-sc["score"].to_numpy(), kind="stable")[:k]].sum()),
                  "ganancia": float(curva[k - 1]) if k else 0.0, "ganancia_max": max(0.0, float(curva.max())),
                  "envios_max": int(curva.argmax() + 1) if curva.max() > 0 else 0,
                  "ganancia_optima_suavizada": M.ganancia_suavizada(
                      curva, M.ventana_suavizado(len(curva), cfg["hpo"]["ventana_ganancia_frac"]))[0],
                  "auc_entregado": auc(y2, sc["score"].to_numpy())}
            for mod in MODELOS_AUC:
                if estado.existe("scores", m, mod):
                    s = estado.leer("scores", m, mod)
                    yy = s[[col_id]].merge(et, on=col_id, how="left")["clase_ternaria"].eq("BAJA+2").to_numpy()
                    f[f"auc_{mod}"] = auc(yy, s["score"].to_numpy())
        if f["maduro"]:
            f["auc_stacking_activo"] = f.get("auc_" + d["scores"]) if d["scores"].startswith("stacking") else None
        diag = estado.leer("diagnostico", m) if estado.existe("diagnostico", m) else None
        if diag is not None:
            niv = diag["nivel"].value_counts()
            sanas = diag[diag["nivel"] != "confirmada"]
            f |= {"rotas": int(niv.get("confirmada", 0)), "probables": int(niv.get("probable", 0)),
                  "drift": int(niv.get("drift", 0)),
                  "psi_var_max": float(sanas["psi"].max()) if sanas["psi"].notna().any() else None,
                  "var_psi_max": sanas.loc[sanas["psi"].idxmax(), "variable"] if sanas["psi"].notna().any() else None,
                  "lista_rotas": ", ".join(diag.loc[diag["nivel"] == "confirmada", "variable"].tolist())}
            top = top_variables(estado, cfg, m)
            psi_top = diag.set_index("variable").reindex(top)["psi"].dropna() if top else pd.Series(dtype=float)
            if len(psi_top):
                f |= {"psi_top10_max": float(psi_top.max()), "var_psi_top10": psi_top.idxmax(), "top10": ", ".join(top)}
        ing = _leer_json(estado.raiz / "logs" / f"ingesta_{m}.json")
        if ing:
            f |= {"faltantes": len(ing.get("faltantes", [])), "no_convertibles": len(ing.get("no_convertibles", {}))}
        cic = _leer_json(estado.raiz / "logs" / f"ciclo_{m}.json")
        if cic:
            f["segundos"] = cic["segundos"].get("total")
        filas.append(f)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------------------- formato
def _mes(m: int) -> str:
    return f"{MESES_ES[m % 100 - 1]} {str(m // 100)[2:]}"


def _m(x) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x / 1e6:,.1f} M".replace(",", "X").replace(".", ",").replace("X", ".")


def _n(x, dec=0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x, dec=2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else _n(100 * x, dec) + " %"


def _v(f: dict, k: str):
    x = f.get(k)
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


# --------------------------------------------------------------------------------------------- gráficos SVG
W, H, ML, MR, MT, MB = 720, 240, 64, 16, 16, 34


def _ejes(vmax: float, fmt, n: int = 4) -> tuple[list[str], callable]:
    vmax = vmax if vmax > 0 else 1.0
    paso = 10 ** math.floor(math.log10(vmax / n))
    paso = min((p * paso for p in (1, 2, 2.5, 5, 10) if vmax / (p * paso) <= n), default=paso * 10)
    top = paso * math.ceil(vmax / paso)
    y = lambda v: MT + (H - MT - MB) * (1 - v / top)  # noqa: E731
    out = []
    v = 0.0
    while v <= top + 1e-12:
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{ML - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
        v += paso
    return out, y


def _xpos(meses: list[int]):
    ancho = (W - ML - MR) / max(len(meses), 1)
    return ancho, (lambda i: ML + ancho * (i + 0.5))


def _x_labels(meses, x) -> list[str]:
    return [f'<text class="tick" x="{x(i):.1f}" y="{H - MB + 18}" text-anchor="middle">{_mes(m)}</text>'
            for i, m in enumerate(meses)]


def _svg(cuerpo: list[str], titulo: str) -> str:
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(titulo)}">'
            + "".join(cuerpo) + f'<line class="axis" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/></svg>')


def grafico_ganancia(df: pd.DataFrame) -> str:
    meses = df["mes"].tolist()
    vmax = max([v for v in df.get("ganancia_max", pd.Series(dtype=float)).fillna(0)] + [1])
    grid, y = _ejes(vmax, lambda v: _m(v).replace(" M", ""))
    ancho, x = _xpos(meses)
    bw = min(36, ancho * 0.45)
    c = grid + _x_labels(meses, x)
    for i, f in enumerate(df.to_dict("records")):
        if not f["maduro"]:
            c.append(f'<text class="pend" x="{x(i):.1f}" y="{H - MB - 8}" text-anchor="middle">pendiente</text>')
            continue
        gan, gmax = _v(f, "ganancia") or 0.0, _v(f, "ganancia_max") or 0.0
        y0, y1 = y(0), y(max(gan, 0))
        c.append(f'<path class="s1" d="M{x(i) - bw / 2:.1f},{y0:.1f} V{y1 + 4:.1f} q0,-4 4,-4 H{x(i) + bw / 2 - 4:.1f} '
                 f'q4,0 4,4 V{y0:.1f} Z"><title>{_mes(f["mes"])}: ganancia {_m(gan)} con {_n(f["envios"])} envíos'
                 f'</title></path>')
        c.append(f'<circle class="s2" cx="{x(i):.1f}" cy="{y(gmax):.1f}" r="5"><title>{_mes(f["mes"])}: máxima posible '
                 f'{_m(gmax)} con {_n(f.get("envios_max"))} envíos</title></circle>')
        c.append(f'<text class="lab" x="{x(i):.1f}" y="{y1 - 8:.1f}" text-anchor="middle">{_m(gan).replace(" M", "")}</text>')
    return _svg(c, "Ganancia por mes")


def grafico_auc(df: pd.DataFrame) -> str:
    d = df[df["maduro"]]
    meses = df["mes"].tolist()
    series = [("auc_stacking_activo", "s1", "stacking"), ("auc_v3", "s2", "v3"), ("auc_v4", "s3", "v4")]
    vals = [v for k, _, _ in series if k in d for v in d[k].dropna()]
    lo = math.floor((min(vals) if vals else 0.9) * 50) / 50 - 0.01
    hi = 1.0
    y = lambda v: MT + (H - MT - MB) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    c = []
    t = lo
    while t <= hi + 1e-9:
        c.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                 f'<text class="tick" x="{ML - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{_n(t, 2)}</text>')
        t = round(t + 0.02, 4)
    _, x = _xpos(meses)
    c += _x_labels(meses, x)
    for k, cls, nombre in series:
        if k not in df:
            continue
        pts = [(i, f[k]) for i, f in enumerate(df.to_dict("records")) if f["maduro"] and _v(f, k) is not None]
        if len(pts) > 1:
            c.append(f'<polyline class="{cls} line" points="' + " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in pts) + '"/>')
        for i, v in pts:
            c.append(f'<circle class="{cls} ring" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4.5"><title>{_mes(meses[i])} · '
                     f'{nombre}: AUC {_n(v, 4)}</title></circle>')
        if pts:
            i, v = pts[-1]
            c.append(f'<text class="lab" x="{x(i) + 10:.1f}" y="{y(v) + 4:.1f}">{nombre}</text>')
    for i, f in enumerate(df.to_dict("records")):
        if not f["maduro"]:
            c.append(f'<text class="pend" x="{x(i):.1f}" y="{H - MB - 8}" text-anchor="middle">pendiente</text>')
    return _svg(c, "AUC por mes")


def grafico_barras(df: pd.DataFrame, col: str, fmt, titulo: str, nota_col: str | None = None) -> str:
    meses = df["mes"].tolist()
    vals = df[col].fillna(0).tolist() if col in df else [0] * len(meses)
    grid, y = _ejes(max(vals + [1e-9]), fmt)
    ancho, x = _xpos(meses)
    bw = min(36, ancho * 0.45)
    c = grid + _x_labels(meses, x)
    for i, (m, v) in enumerate(zip(meses, vals)):
        y0, y1 = y(0), y(v)
        alto = y0 - y1
        r = min(4, alto)
        c.append(f'<path class="s1" d="M{x(i) - bw / 2:.1f},{y0:.1f} V{y1 + r:.1f} q0,-{r} {r},-{r} '
                 f'H{x(i) + bw / 2 - r:.1f} q{r},0 {r},{r} V{y0:.1f} Z"><title>{_mes(m)}: {fmt(v)}</title></path>')
        c.append(f'<text class="lab" x="{x(i):.1f}" y="{y1 - 6:.1f}" text-anchor="middle">{fmt(v)}</text>')
    return _svg(c, titulo)


def grafico_roturas(df: pd.DataFrame) -> str:
    meses = df["mes"].tolist()
    cats = [("rotas", "s1", "confirmadas"), ("probables", "s2", "probables"), ("drift", "s3", "drift")]
    tot = [sum(int(_v(f, k) or 0) for k, _, _ in cats) for f in df.to_dict("records")]
    grid, y = _ejes(max(tot + [1]), lambda v: _n(v))
    ancho, x = _xpos(meses)
    bw = min(36, ancho * 0.45)
    c = grid + _x_labels(meses, x)
    for i, f in enumerate(df.to_dict("records")):
        base = 0
        for k, cls, nombre in cats:
            v = int(_v(f, k) or 0)
            if v == 0:
                continue
            y0, y1 = y(base), y(base + v)
            gap = 2 if base > 0 else 0
            c.append(f'<rect class="{cls}" x="{x(i) - bw / 2:.1f}" y="{y1:.1f}" width="{bw:.1f}" '
                     f'height="{max(y0 - y1 - gap, 1):.1f}" rx="2"><title>{_mes(f["mes"])}: {v} {nombre}</title></rect>')
            base += v
        c.append(f'<text class="lab" x="{x(i):.1f}" y="{y(base) - 6:.1f}" text-anchor="middle">{base}</text>')
    return _svg(c, "Variables marcadas por el detector")


def grafico_psi(df: pd.DataFrame) -> str:
    meses = df["mes"].tolist()
    tope = 1.0
    series = [("psi_score", "s1", "score entregado"), ("psi_var_max", "s2", "máx. variables")]
    grid, y = _ejes(tope, lambda v: _n(v, 2))
    _, x = _xpos(meses)
    c = grid + _x_labels(meses, x)
    for ref, nombre in ((0.10, "atención"), (0.25, "alerta")):
        c.append(f'<line class="ref" x1="{ML}" x2="{W - MR}" y1="{y(ref):.1f}" y2="{y(ref):.1f}"/>'
                 f'<text class="tick" x="{W - MR - 4}" y="{y(ref) - 4:.1f}" text-anchor="end">{_n(ref, 2)} {nombre}</text>')
    for k, cls, nombre in series:
        pts = [(i, f[k]) for i, f in enumerate(df.to_dict("records")) if _v(f, k) is not None]
        if len(pts) > 1:
            c.append(f'<polyline class="{cls} line" points="' + " ".join(f"{x(i):.1f},{y(min(v, tope)):.1f}"
                                                                         for i, v in pts) + '"/>')
        for i, v in pts:
            extra = f' ({df.iloc[i]["var_psi_max"]})' if k == "psi_var_max" and "var_psi_max" in df else ""
            c.append(f'<circle class="{cls} ring" cx="{x(i):.1f}" cy="{y(min(v, tope)):.1f}" r="4.5"><title>'
                     f'{_mes(meses[i])} · {nombre}: PSI {_n(v, 3)}{html.escape(str(extra))}</title></circle>')
            if v > tope:
                c.append(f'<text class="lab" x="{x(i):.1f}" y="{y(tope) - 8:.1f}" text-anchor="middle">▲ {_n(v, 1)}</text>')
        if pts:
            i, v = pts[-1]
            c.append(f'<text class="lab" x="{x(i) + 10:.1f}" y="{y(min(v, tope)) + 4:.1f}">{nombre}</text>')
    return _svg(c, "PSI por mes")


# ------------------------------------------------------------------------------------------------------ HTML
CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--warn:#b25b00}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--warn:#f5a623}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--warn:#f5a623}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
padding:24px;min-height:100vh;box-sizing:border-box}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}
.sub{color:var(--text-secondary);margin:0 0 12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0 20px}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--text-secondary);font-size:12px}.tile .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px;margin-bottom:16px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}.ref{stroke:var(--axis);stroke-dasharray:4 4}
.tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.lab{fill:var(--text-primary);font-size:11px;font-variant-numeric:tabular-nums}
.pend{fill:var(--text-secondary);font-size:11px;font-style:italic}
path.s1,rect.s1{fill:var(--s1)}rect.s2{fill:var(--s2)}rect.s3{fill:var(--s3)}
circle.s2{fill:var(--s2);stroke:var(--surface-1);stroke-width:2}
.line{fill:none;stroke-width:2}.line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2)}.line.s3{stroke:var(--s3)}
circle.ring{stroke:var(--surface-1);stroke-width:2}circle.ring.s1{fill:var(--s1)}circle.ring.s2{fill:var(--s2)}circle.ring.s3{fill:var(--s3)}
path:hover,rect:hover,circle:hover{opacity:.8}
.leg{display:flex;gap:14px;color:var(--text-secondary);font-size:12px;margin:4px 0 8px;flex-wrap:wrap}
.leg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:500}td:first-child,th:first-child{text-align:left}
td.wrap{white-space:normal;text-align:left;color:var(--text-secondary);font-size:12px}
.scroll{overflow-x:auto}.warn{color:var(--warn);font-weight:600}
"""


def _leyenda(items) -> str:
    return '<div class="leg">' + "".join(f'<span><i style="background:var(--{c})"></i>{t}</span>' for c, t in items) + "</div>"


def generar(estado: Estado, cfg: dict, ruta: Path, hasta: int | None = None) -> Path:
    """Escribe el HTML en `ruta` y su tabla al lado (dashboard*.html -> monitoreo*.csv). `hasta`: ver `metricas`."""
    todo = metricas(estado, cfg, hasta)
    desde = cfg["dashboard"]["desde"]
    df = todo[todo["mes"].map(cal.a_indice) >= cal.a_indice(desde)].reset_index(drop=True)
    if df.empty:
        df = todo
    mad = df[df["maduro"]] if len(df) else df
    ult = df.iloc[-1].to_dict() if len(df) else {}
    auc_med = mad["auc_stacking_activo"].dropna().mean() if "auc_stacking_activo" in mad else None
    tiles = [("Último mes puntuado", _mes(int(ult["mes"])) if ult else "–"),
             ("Clientes a contactar (último mes)", f'{_n(ult.get("envios"))} ({_pct(ult.get("pct_envios"))})'),
             ("Ganancia realizada acumulada", _m(mad["ganancia"].sum()) if "ganancia" in mad and len(mad) else "–"),
             ("Meses con resultado", f"{len(mad)} de {len(df)}"),
             ("AUC medio del stacking", _n(auc_med, 4) if auc_med == auc_med and auc_med is not None else "–")]
    def resultado(f):
        return "completo" if f["maduro"] else ("pendiente (BAJA+1 conocida)" if f.get("baja1_conocida") else "pendiente")

    filas = []
    for f in df.to_dict("records"):
        filas.append("<tr>" + "".join(f"<td>{x}</td>" for x in [
            _mes(f["mes"]), resultado(f), _n(f["clientes"]), _n(f["envios"]), _pct(f["pct_envios"]),
            _m(_v(f, "ganancia")), _m(_v(f, "ganancia_optima_suavizada")), _n(_v(f, "auc_entregado"), 3),
            _n(_v(f, "baja2")), _n(_v(f, "psi_score"), 3), _n(_v(f, "psi_top10_max"), 3)]) + "</tr>")
    cab = ["Mes", "Resultado", "Clientes", "Enviados", "% enviado", "Ganancia realizada", "Óptima suavizada", "AUC",
           "BAJA+2 reales", "PSI score", "PSI máx. top-10"]
    det = []
    for f in df.to_dict("records"):
        rotas = int(_v(f, "rotas") or 0)
        det.append("<tr>" + "".join(f"<td>{x}</td>" for x in [
            _mes(f["mes"]), NOMBRE_ESTRATEGIA.get(f["estrategia"], f["estrategia"]), _n(_v(f, "envios_umbral")),
            _n(_v(f, "envios_referencia")), _m(_v(f, "ganancia_max")),
            _n(_v(f, "envios_max")), _n(_v(f, "aciertos")), _n(_v(f, "auc_stacking_logistico"), 4),
            _n(_v(f, "auc_promedio"), 4), _n(_v(f, "auc_v3"), 4), _n(_v(f, "auc_v4"), 4),
            _pct(_v(f, "tasa_baja2"), 3), _pct(_v(f, "tasa_baja1"), 3),
            f'<span class="warn">{rotas}</span>' if rotas >= 10 else str(rotas), _n(_v(f, "probables")),
            _n(_v(f, "drift")), _n(_v(f, "psi_var_max"), 2), html.escape(str(f.get("var_psi_top10") or "–")),
            _n(_v(f, "faltantes")), _n(_v(f, "no_convertibles")), _n(_v(f, "segundos"))]) + "</tr>")
    cab_det = ["Mes", "Envío decidido por", "Envíos por umbral", "Envíos de referencia", "Máx. posible",
               "Envíos del máx.", "Aciertos", "AUC stacking", "AUC promedio", "AUC v3", "AUC v4", "Tasa BAJA+2", "Tasa BAJA+1", "Rotas", "Probables", "Drift",
               "PSI máx. variables", "Variable del PSI top-10", "Col. faltantes", "Col. no numéricas", "Seg."]
    rotas_txt = "".join(f'<tr><td>{_mes(f["mes"])}</td><td class="wrap">{html.escape(f.get("lista_rotas") or "—")}</td></tr>'
                        for f in df.to_dict("records"))
    filas_integracion = []
    for f in df.to_dict("records"):
        if _v(f, "ranking_referencia") is None:
            continue
        valores = [_mes(f["mes"]), html.escape(str(f["ranking_referencia"])), html.escape(str(f["stacking_principal"])),
                   _n(_v(f, "envios_adaptativa")), _n(_v(f, "envios_robusta")), _n(_v(f, "envios_intermedia")),
                   _n(_v(f, "envios_umbral")), _n(_v(f, "envios_stacking_robusto")),
                   _n(_v(f, "envios_stacking_contemporaneo")), _n(_v(f, "envios_stacking_temporal")),
                   _n(_v(f, "envios_stacking_contemporaneo_robusto")), _n(f["envios"]),
                   _n(_v(f, "target_diagnosticado")), html.escape(str(_v(f, "nivel_target") or "–")),
                   _n(_v(f, "ratio_target"), 3), _n(_v(f, "peso_target"), 2),
                   *[_n(_v(f, "auc_" + mod), 4) for mod in MODELOS_AUC[4:]]]
        filas_integracion.append("<tr>" + "".join(f"<td>{v}</td>" for v in valores) + "</tr>")
    cab_integracion = ["Mes", "Ranking de referencia", "Stacking principal", "Adaptativa", "Robusta", "Intermedia", "Umbral principal",
                       "Umbral robusto (sombra)", "Umbral contemporáneo (sombra)", "Umbral temporal (sombra)",
                       "Umbral contemporáneo robusto (sombra)", "Enviados", "Target diagnosticado",
                       "Nivel", "Ratio", "Peso robusto", *["AUC " + m for m in MODELOS_AUC[4:]]]
    bloque_integracion = ('<div class="card"><h2>Política integrada y diagnóstico al decidir</h2><p class="sub">'
                          'Las referencias y los modelos en sombra son diagnósticos; no son envíos adicionales. '
                          'El target diagnosticado corresponde al último mes maduro al decidir.</p><div class="scroll"><table><thead><tr>'
                          + "".join(f"<th>{c}</th>" for c in cab_integracion) + "</tr></thead><tbody>"
                          + "".join(filas_integracion) + "</tbody></table></div></div>") if filas_integracion else ""
    foto = f"Foto al procesar {_mes(hasta)}: solo con lo que se sabía ese mes. " if hasta else ""
    descripcion = ("La política integrada usa el promedio simple de respaldo y, cuando hay suficientes scores "
                   "maduros, el umbral económico del stacking principal configurado. Las referencias y los otros stackings "
                   "se informan en paralelo; no hay piso ni tope obligatorio." if filas_integracion else
                   f'El pipeline original usa v3 y v4, stacking y tope histórico entre '
                   f'{_n(100 * cfg["entrega"]["tope_min"])} % y {_n(100 * cfg["entrega"]["tope_max"])} %.')
    cuerpo = f"""
<h1>Monitoreo del modelo de churn</h1>
<p class="sub">{foto}{descripcion} El resultado real de un mes se conoce 2 meses después.</p>
<div class="tiles">{"".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in tiles)}</div>
<div class="grid2">
 <div class="card"><h2>Ganancia por mes</h2><p class="sub">Con la lista enviada, contra la máxima posible con el mismo score.</p>
  {_leyenda([("s1", "ganancia realizada"), ("s2", "máxima posible")])}{grafico_ganancia(df)}</div>
 <div class="card"><h2>AUC contra BAJA+2</h2><p class="sub">Solo meses con resultado completo.</p>
  {_leyenda([("s1", "stacking"), ("s2", "v3"), ("s3", "v4")])}{grafico_auc(df)}</div>
 <div class="card"><h2>Clientes contactados</h2><p class="sub">Porcentaje de la cartera del mes.</p>
  {grafico_barras(df, "pct_envios", lambda v: _pct(v, 1), "Porcentaje de envíos")}</div>
 <div class="card"><h2>Variables marcadas por el detector de roturas</h2><p class="sub">Confirmadas: se anulan ese mes y el
  modelo usa el último valor válido del cliente. Probables y drift: se informan, no se tocan.</p>
  {_leyenda([("s1", "confirmadas"), ("s2", "probables"), ("s3", "drift")])}{grafico_roturas(df)}</div>
 <div class="card"><h2>Estabilidad (PSI contra el mes anterior)</h2><p class="sub">Menos de 0,10 es estable; más de 0,25
  conviene revisar. Escala cortada en 1: los valores mayores se rotulan con ▲.</p>
  {_leyenda([("s1", "score entregado"), ("s2", "máximo entre variables no anuladas")])}{grafico_psi(df)}</div>
 <div class="card"><h2>Tiempo del ciclo mensual</h2><p class="sub">Segundos de datos, modelos, stacking, entrega y reporte.</p>
  {grafico_barras(df, "segundos", lambda v: _n(v), "Segundos por mes")}</div>
</div>
<div class="card"><h2>Tabla completa</h2><p class="sub">AUC y óptima suavizada del score con el que se decidió el envío.
PSI score: contra el mes anterior. PSI máx. top-10: máximo PSI contra el mes anterior entre las 10 variables más
asociadas a BAJA+2 en el último mes con resultado conocido.</p><div class="scroll"><table><thead><tr>
{"".join(f"<th>{c}</th>" for c in cab)}</tr></thead><tbody>{"".join(filas)}</tbody></table></div></div>
<div class="card" style="margin-top:16px"><h2>Detalle por mes</h2><div class="scroll"><table><thead><tr>
{"".join(f"<th>{c}</th>" for c in cab_det)}</tr></thead><tbody>{"".join(det)}</tbody></table></div></div>
{bloque_integracion}
<div class="card" style="margin-top:16px"><h2>Variables con rotura confirmada por mes</h2><div class="scroll"><table>
<thead><tr><th>Mes</th><th style="text-align:left">Variables</th></tr></thead><tbody>{rotas_txt}</tbody></table></div></div>
"""
    pagina = (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" '
              f'content="width=device-width,initial-scale=1"><title>Monitoreo del modelo de churn</title>'
              f'<style>{CSS}</style></head><body><div class="viz-root">{cuerpo}</div></body></html>')
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(pagina, encoding="utf-8")
    tabla = ruta.with_name(ruta.stem.replace("dashboard", "monitoreo", 1) + ".csv")
    df.drop(columns=[c for c in ("lista_rotas", "top10") if c in df]).to_csv(tabla, index=False)
    return ruta
