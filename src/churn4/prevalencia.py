"""Monitoreo causal (en el sentido temporal) del target, sin cambiar las etiquetas."""
from __future__ import annotations

import json
from statistics import median

from . import calendario as cal

CLASES = {"BAJA+1", "BAJA+2", "CONTINUA"}


def diagnosticar(estado, cfg: dict, origen: int) -> list[dict]:
    """Cada mes se compara solo con meses anteriores; nunca se leen targets inmaduros."""
    c = cfg["prevalencia"]
    n, minimo = c["ventana"], c["min_meses"]
    bajo, alto, peso = c["ratio_bajo"], c["ratio_alto"], c["peso_anomalo"]
    if not (1 <= minimo <= n and 0 < bajo < 1 < alto and 0 < peso <= 1):
        raise ValueError("configuración de prevalencia inválida")
    vista = estado.vista(origen)
    col_id = cfg["columnas"]["id"]
    filas = []
    for j in sorted(vista.meses_etiquetados()):
        et = vista.etiquetas(j)
        if (et.empty or et[col_id].isna().any() or not et[col_id].is_unique
                or not et["clase_ternaria"].isin(CLASES).all()
                or not et["madura_en"].eq(cal.mes_madurez(j)).all()):
            raise ValueError(f"etiquetas inválidas: {j}")
        conteo = int(et["clase_ternaria"].eq("BAJA+2").sum())
        tasa = conteo / len(et)
        # Ventana de meses calendario; no se rellenan faltantes.
        prev = [r for r in filas if 1 <= cal.diferencia(j, r["mes"]) <= n]
        med = median(r["tasa"] for r in prev) if len(prev) >= minimo else None
        ratio = tasa / med if med is not None and med > 0 else None
        nivel = ("sin_referencia" if ratio is None else "baja" if ratio < bajo
                 else "alta" if ratio > alto else "normal")
        consecutivos = 0
        if nivel in ("baja", "alta"):
            consecutivos = 1
            if filas and filas[-1]["nivel"] == nivel and cal.diferencia(j, filas[-1]["mes"]) == 1:
                consecutivos += filas[-1]["consecutivos"]
        filas.append(dict(mes=j, madura_en=cal.mes_madurez(j), clientes=len(et), baja2=conteo,
                          tasa=tasa, referencia=med, ratio=ratio, nivel=nivel,
                          meses_referencia=[r["mes"] for r in prev], consecutivos=consecutivos,
                          peso_robusto=peso if nivel in ("baja", "alta") else 1.0))
    return filas


def registrar(estado, cfg: dict, origen: int) -> list[dict]:
    """Foto inmutable por origen. No toca targets ni decisiones de envío."""
    filas = diagnosticar(estado, cfg, origen)
    ruta = estado.raiz / "diagnostico" / "prevalencia" / f"{origen}.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps({"origen": origen, "config": cfg["prevalencia"], "meses": filas},
                       indent=2, sort_keys=True, allow_nan=False)
    if ruta.exists():
        if ruta.read_text() != texto:
            raise RuntimeError(f"diagnóstico de prevalencia incompatible: {ruta}")
    else:
        tmp = ruta.with_suffix(".tmp")
        tmp.write_text(texto)
        tmp.replace(ruta)
    return filas
