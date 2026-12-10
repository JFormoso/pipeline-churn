"""Datos sintéticos y utilidades para las pruebas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn4 import calendario as cal
from churn4 import ciclo
from churn4.almacen import Estado
from churn4.config import cargar

VARIABLES = ["mcuenta", "mtarjeta", "ctrx", "Visa_msaldo", "tflag", "cliente_edad"]


def generar(meses: list[int], n: int = 1500, semilla: int = 7) -> dict[int, pd.DataFrame]:
    """Panel sintético: clientes que entran, se van, vuelven; variables con ceros, NA y escala estable."""
    rng = np.random.default_rng(semilla)
    base_ids = np.arange(1, n + 1)
    nivel = rng.lognormal(10, 1, n)
    edad = rng.integers(20, 80, n).astype(float)
    tiene_visa = rng.random(n) < 0.7
    activos = set(base_ids[: int(n * 0.9)].tolist())
    siguiente = n + 1
    out = {}
    for t, m in enumerate(meses):
        # bajas y altas
        bajas = {i for i in activos if rng.random() < 0.02}
        activos -= bajas
        nuevos = set(range(siguiente, siguiente + int(n * 0.02)))
        siguiente += len(nuevos)
        activos |= nuevos
        ids = np.array(sorted(activos))
        k = len(ids)
        idx = np.clip(ids - 1, 0, n - 1)
        x = pd.DataFrame({"numero_de_cliente": ids, "foto_mes": m})
        x["mcuenta"] = nivel[idx] * rng.lognormal(0, 0.1, k) * np.where(rng.random(k) < 0.15, 0, 1)
        x["mtarjeta"] = nivel[idx] * 0.3 * rng.lognormal(0, 0.2, k) * np.where(rng.random(k) < 0.3, 0, 1)
        x["ctrx"] = rng.poisson(5 + (idx % 7), k).astype(float)
        visa = np.where(tiene_visa[idx], nivel[idx] * 0.1 * rng.lognormal(0, 0.15, k), np.nan)
        x["Visa_msaldo"] = visa
        x["tflag"] = (rng.random(k) < 0.4).astype(float)
        x["cliente_edad"] = edad[idx] + t / 12
        out[m] = x
    return out


def escribir_inputs(datos: dict[int, pd.DataFrame], carpeta: Path) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    for m, df in datos.items():
        df.to_csv(carpeta / f"{m}.csv", index=False)


def correr(datos: dict[int, pd.DataFrame], raiz: Path, cfg: dict | None = None, features: bool = True) -> Estado:
    cfg = cfg or config_prueba()
    escribir_inputs(datos, raiz / "input")
    estado = Estado(raiz / "estado")
    for m in sorted(datos):
        ciclo.procesar_datos(estado, cfg, m, raiz / "input" / f"{m}.csv", construir_features=features)
    return estado


def config_prueba() -> dict:
    cfg = cargar()
    return cfg


@pytest.fixture
def cfg():
    return config_prueba()


@pytest.fixture
def meses_2019():
    return cal.rango(201901, 201912)
