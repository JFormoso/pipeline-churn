"""Ingesta y validación del archivo mensual input/<yyyymm>.csv.

- El esquema (lista y orden de variables) se fija con el primer mes ingerido y no cambia.
- Columnas faltantes: quedan en NA y se informan (el detector las marca como rotura confirmada).
- Columnas nuevas: se ignoran y se informan. Columnas prohibidas (clase_ternaria): se descartan y se informan.
- Valores no numéricos: se convierten a NA y se cuentan por columna.
- Errores que frenan el ciclo: foto_mes distinto del nombre, ids nulos o duplicados, meses fuera de orden.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import calendario as cal
from .almacen import Estado


class ArchivoInvalido(ValueError):
    pass


def _ruta_esquema(estado: Estado) -> Path:
    return estado.raiz / "esquema" / "esquema.json"


def leer_esquema(estado: Estado) -> list[str] | None:
    r = _ruta_esquema(estado)
    return json.loads(r.read_text())["variables"] if r.exists() else None


def ingerir(estado: Estado, cfg: dict, ruta: Path | str, mes: int, forzar: bool = False) -> dict:
    col_id, col_mes = cfg["columnas"]["id"], cfg["columnas"]["mes"]
    prohibidas = set(cfg["columnas"].get("prohibidas", []))
    previos = estado.meses("crudo")
    if previos and mes not in previos and cal.diferencia(mes, previos[-1]) != 1:
        raise ArchivoInvalido(f"meses fuera de orden: último ingerido {previos[-1]}, llega {mes}")

    df = pd.read_csv(ruta, dtype=str, keep_default_na=True, na_values=["", "NA", "NaN", "nan", "NULL"])
    rep: dict = {"mes": mes, "archivo": str(ruta), "filas": int(len(df))}
    for c in (col_id, col_mes):
        if c not in df.columns:
            raise ArchivoInvalido(f"falta la columna {c}")
    meses_archivo = pd.to_numeric(df[col_mes], errors="coerce")
    if meses_archivo.isna().any() or (meses_archivo != mes).any():
        raise ArchivoInvalido(f"foto_mes distinto de {mes}: {sorted(meses_archivo.dropna().unique().tolist())[:5]}")
    ids = pd.to_numeric(df[col_id], errors="coerce")
    if ids.isna().any():
        raise ArchivoInvalido(f"{int(ids.isna().sum())} filas sin {col_id} válido")
    if ids.duplicated().any():
        raise ArchivoInvalido(f"{int(ids.duplicated().sum())} {col_id} duplicados")

    rep["prohibidas_descartadas"] = sorted(prohibidas & set(df.columns))
    df = df.drop(columns=rep["prohibidas_descartadas"])
    columnas = [c for c in df.columns if c not in (col_id, col_mes)]
    esquema = leer_esquema(estado)
    if esquema is None:
        esquema = columnas
        _ruta_esquema(estado).write_text(json.dumps({"variables": esquema, "fijado_en": mes}, indent=1))
    rep["faltantes"] = [v for v in esquema if v not in df.columns]
    rep["nuevas_ignoradas"] = [c for c in columnas if c not in esquema]

    salida = {col_id: ids.astype(np.int64).to_numpy(), col_mes: np.full(len(df), mes, dtype=np.int32)}
    no_conv = {}
    for v in esquema:
        if v in df.columns:
            texto = df[v]
            num = pd.to_numeric(texto, errors="coerce")
            malos = int((num.isna() & texto.notna()).sum())
            if malos:
                no_conv[v] = malos / max(len(df), 1)
            salida[v] = num.astype("float64").to_numpy()
        else:
            salida[v] = np.full(len(df), np.nan)
    rep["no_convertibles"] = no_conv
    crudo = pd.DataFrame(salida).sort_values(col_id, kind="stable").reset_index(drop=True)
    rep["escritura"] = estado.escribir_una_vez(crudo, "crudo", mes, forzar=forzar)
    (estado.raiz / "logs" / f"ingesta_{mes}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep
