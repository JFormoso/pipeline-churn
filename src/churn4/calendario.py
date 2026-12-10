"""Aritmética de meses yyyymm, ventanas de entrenamiento y reglas de madurez del target.

Reglas (DECISIONES.md):
  - El archivo del mes t está disponible desde t.
  - El target BAJA+2 del mes j necesita los archivos j+1 y j+2: madura en t = j+2.
  - Ventana de entrenamiento para predecir m: meses m-7 .. m-2 (6 meses calendario).
  - Un mes faltante NO se reemplaza por uno anterior: se informa.
"""
from __future__ import annotations


def a_indice(mes: int) -> int:
    a, m = divmod(int(mes), 100)
    if not 1 <= m <= 12:
        raise ValueError(f"mes inválido: {mes}")
    return a * 12 + (m - 1)


def de_indice(i: int) -> int:
    a, m = divmod(int(i), 12)
    return a * 100 + m + 1


def sumar(mes: int, k: int) -> int:
    return de_indice(a_indice(mes) + k)


def diferencia(a: int, b: int) -> int:
    """Meses de b a a (a - b)."""
    return a_indice(a) - a_indice(b)


def rango(desde: int, hasta: int) -> list[int]:
    """Meses calendario desde..hasta inclusive."""
    return [de_indice(i) for i in range(a_indice(desde), a_indice(hasta) + 1)]


def mes_madurez(j: int) -> int:
    """Mes en que se conoce el target BAJA+2 del mes j."""
    return sumar(j, 2)


def target_maduro(j: int, origen: int) -> bool:
    return a_indice(j) <= a_indice(origen) - 2


def ventana_entrenamiento(m: int, desde: int = 7, hasta: int = 2) -> list[int]:
    """Meses calendario m-desde .. m-hasta. Verifica el largo."""
    meses = rango(sumar(m, -desde), sumar(m, -hasta))
    assert len(meses) == desde - hasta + 1, meses
    assert all(target_maduro(j, m) for j in meses)
    return meses


def verificar_ventana(m: int, disponibles: set[int], desde: int = 7, hasta: int = 2) -> dict:
    """Ventana calendario y qué meses faltan. No sustituye meses faltantes."""
    meses = ventana_entrenamiento(m, desde, hasta)
    faltan = [j for j in meses if j not in disponibles]
    return {"mes": m, "ventana": meses, "faltan": faltan,
            "efectivos": [j for j in meses if j in disponibles],
            "completa": not faltan}
