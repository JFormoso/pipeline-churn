"""Resumen agregado de scores por mes (sin datos de clientes), para diagnosticar cambios de escala.

uso: uv run python herramientas/diagnostico_scores.py prueba/estado 202003 202007
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

estado = Path(sys.argv[1])
desde, hasta = int(sys.argv[2]), int(sys.argv[3])
meses = [m for m in sorted(int(p.stem) for p in (estado / "scores" / "v3").glob("*.parquet")) if desde <= m <= hasta]
filas = []
for m in meses:
    for mod in ("v3", "v4", "promedio", "stacking_logistico"):
        p = estado / "scores" / mod / f"{m}.parquet"
        if not p.exists():
            continue
        s = pd.read_parquet(p)["score"].to_numpy()
        q = np.quantile(s, [0.5, 0.9, 0.97, 0.99])
        top = np.sort(s)[::-1]
        filas.append({"mes": m, "modelo": mod, "media": s.mean(), "p50": q[0], "p90": q[1], "p97": q[2], "p99": q[3],
                      "n>=2.5%": int((s >= 0.025).sum()), "score_en_puesto_3000": top[min(2999, len(s) - 1)],
                      "score_en_puesto_5000": top[min(4999, len(s) - 1)]})
pd.set_option("display.width", 200)
print(pd.DataFrame(filas).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

print("\nCorrelación de rangos entre meses consecutivos (mismos clientes), v3 y v4:")
for mod in ("v3", "v4"):
    for a, b in zip(meses, meses[1:]):
        try:
            x = pd.read_parquet(estado / "scores" / mod / f"{a}.parquet")
            y = pd.read_parquet(estado / "scores" / mod / f"{b}.parquet")
            z = x.merge(y, on=x.columns[0], suffixes=("_a", "_b"))
            print(f"  {mod} {a}->{b}: {z['score_a'].rank().corr(z['score_b'].rank()):.3f}")
        except Exception as e:                                   # noqa: BLE001
            print(f"  {mod} {a}->{b}: no disponible ({e})")

for m in meses:
    p = estado / "scores" / "stacking_logistico" / f"{m}.json"
    if p.exists():
        meta = json.loads(p.read_text())
        print(f"\nstacking {m}: entrenado con {meta['meses_entrenamiento']}")
        print("  " + ", ".join(f"{k} {v:+.3f}" for k, v in meta["coeficientes"].items()))

print("\nRoturas confirmadas por mes:")
for m in meses:
    p = estado / "diagnostico" / f"{m}.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        print(f"  {m}: {int((d['nivel'] == 'confirmada').sum())} confirmadas, {int((d['nivel'] == 'probable').sum())} probables")
