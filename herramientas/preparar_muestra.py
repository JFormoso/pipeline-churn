"""Parte un parquet con varios meses en archivos input/<yyyymm>.csv (como los entrega la cátedra).

Uso: uv run python herramientas/preparar_muestra.py <archivo.parquet> <carpeta_input> [--hasta 202009]
Descarta clase_ternaria si viene. No toca nada fuera de la carpeta indicada.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("parquet")
ap.add_argument("salida")
ap.add_argument("--desde", type=int, default=201901)
ap.add_argument("--hasta", type=int, default=202009)
a = ap.parse_args()
d = pd.read_parquet(a.parquet).drop(columns=["clase_ternaria"], errors="ignore")
out = Path(a.salida)
out.mkdir(parents=True, exist_ok=True)
for m, g in d.groupby("foto_mes"):
    if a.desde <= m <= a.hasta:
        g.to_csv(out / f"{m}.csv", index=False)
        print(m, len(g))
