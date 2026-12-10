"""Target por presencia de clientes en los archivos ya ingeridos.

Para un cliente presente en j:
  BAJA+1   si no está en j+1
  BAJA+2   si está en j+1 y no en j+2
  CONTINUA si está en j+1 y en j+2
Solo se calcula cuando existen los archivos j+1 y j+2. Antes, el target es desconocido: no se guarda nada
(nunca se interpreta como negativo). El archivo de etiquetas registra el mes en que maduró.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import calendario as cal
from .almacen import Estado


def construir(ids_j: np.ndarray, ids_j1: np.ndarray, ids_j2: np.ndarray) -> np.ndarray:
    en1 = np.isin(ids_j, ids_j1)
    en2 = np.isin(ids_j, ids_j2)
    return np.where(~en1, "BAJA+1", np.where(~en2, "BAJA+2", "CONTINUA"))


def actualizar(estado: Estado, cfg: dict, hasta: int) -> list[int]:
    """Calcula las etiquetas que maduran con los archivos <= hasta y todavía no existen."""
    col_id, col_mes = cfg["columnas"]["id"], cfg["columnas"]["mes"]
    crudos = set(m for m in estado.meses("crudo") if cal.a_indice(m) <= cal.a_indice(hasta))
    hechos = []
    for j in sorted(crudos):
        j1, j2 = cal.sumar(j, 1), cal.sumar(j, 2)
        if j1 not in crudos or j2 not in crudos or estado.existe("etiquetas", j):
            continue
        ids = [estado.leer("crudo", m, columnas=[col_id])[col_id].to_numpy() for m in (j, j1, j2)]
        df = pd.DataFrame({col_id: ids[0], col_mes: j, "clase_ternaria": construir(*ids),
                           "madura_en": j2})
        estado.escribir_una_vez(df, "etiquetas", j)
        hechos.append(j)
    return hechos


def binario(clase: pd.Series, opcion_baja1: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target y pesos de entrenamiento según la opción de BAJA+1 (se elige en la búsqueda de hiperparámetros).

    opcion_baja1: "negativo" (y=0, peso 1) | "excluido" (fila fuera) | "positivo_<w>" (y=1, peso w).
    BAJA+2 siempre y=1 peso 1; CONTINUA siempre y=0 peso 1. Devuelve (mascara_filas, y, peso).
    El peso entra a LightGBM como `weight`: multiplica gradiente y hessiano de la fila en la log-loss."""
    c = clase.to_numpy()
    es_b1, es_b2 = c == "BAJA+1", c == "BAJA+2"
    if opcion_baja1 == "negativo":
        return np.ones(len(c), bool), es_b2.astype(np.int8), np.ones(len(c))
    if opcion_baja1 == "excluido":
        m = ~es_b1
        return m, es_b2[m].astype(np.int8), np.ones(int(m.sum()))
    if opcion_baja1.startswith("positivo_"):
        w = float(opcion_baja1.split("_", 1)[1])
        return np.ones(len(c), bool), (es_b1 | es_b2).astype(np.int8), np.where(es_b1, w, 1.0)
    raise ValueError(f"opción de BAJA+1 desconocida: {opcion_baja1}")
