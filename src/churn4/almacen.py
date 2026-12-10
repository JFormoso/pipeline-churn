"""Estado del pipeline en disco y acceso controlado por disponibilidad temporal.

Toda lectura de datos para una decisión pasa por una `Vista(origen)`: solo expone archivos de meses <= origen
y targets maduros al origen (j <= origen - 2). Pedir algo posterior lanza `FugaTemporal`.

Escritura: `escribir_una_vez` es idempotente (mismo contenido = no hace nada) y se niega a sobrescribir un
artefacto con contenido distinto, salvo `forzar=True`, que queda registrado.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from . import calendario as cal


class FugaTemporal(RuntimeError):
    pass


class ArtefactoInmutable(RuntimeError):
    pass


def _hash_df(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


class Estado:
    """Carpetas: crudo/, etiquetas/, estadisticas/, diagnostico/, tratado/, features/, logs/."""

    SUBS = ("crudo", "etiquetas", "estadisticas", "diagnostico", "tratado", "features", "logs", "esquema")

    def __init__(self, raiz: Path | str):
        self.raiz = Path(raiz)
        for s in self.SUBS:
            (self.raiz / s).mkdir(parents=True, exist_ok=True)

    # --- rutas ---
    def ruta(self, tipo: str, mes: int | None = None, sub: str | None = None) -> Path:
        base = self.raiz / tipo
        if sub:
            base = base / sub
        return base / f"{mes}.parquet" if mes is not None else base

    def meses(self, tipo: str, sub: str | None = None) -> list[int]:
        carpeta = self.ruta(tipo, sub=sub)
        if not carpeta.exists():
            return []
        return sorted(int(p.stem) for p in carpeta.glob("*.parquet") if p.stem.isdigit())

    def existe(self, tipo: str, mes: int, sub: str | None = None) -> bool:
        return self.ruta(tipo, mes, sub).exists()

    # --- escritura inmutable ---
    def escribir_una_vez(self, df: pd.DataFrame, tipo: str, mes: int, sub: str | None = None,
                         forzar: bool = False) -> str:
        ruta = self.ruta(tipo, mes, sub)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df = df.reset_index(drop=True)
        if ruta.exists():
            previo = pd.read_parquet(ruta)
            if list(previo.columns) == list(df.columns) and len(previo) == len(df) and \
                    _hash_df(previo) == _hash_df(df.astype(previo.dtypes.to_dict())):
                return "sin_cambios"
            if not forzar:
                raise ArtefactoInmutable(f"{ruta} ya existe con otro contenido; no se sobrescribe")
            self.log_evento("sobrescritura_forzada", {"ruta": str(ruta)})
        tmp = ruta.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(ruta)
        return "escrito"

    def leer(self, tipo: str, mes: int, sub: str | None = None, columnas: list[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(self.ruta(tipo, mes, sub), columns=columnas)

    def log_evento(self, evento: str, datos: dict) -> None:
        with open(self.raiz / "logs" / "eventos.jsonl", "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "evento": evento, **datos},
                               ensure_ascii=False, default=str) + "\n")

    def vista(self, origen: int) -> "Vista":
        return Vista(self, origen)


class Vista:
    """Lo que se sabe al procesar el mes `origen`."""

    def __init__(self, estado: Estado, origen: int):
        self.estado, self.origen = estado, int(origen)

    def _chequear(self, mes: int, que: str) -> None:
        if cal.a_indice(mes) > cal.a_indice(self.origen):
            raise FugaTemporal(f"{que} de {mes} no está disponible en {self.origen}")

    def meses(self, tipo: str, sub: str | None = None) -> list[int]:
        return [m for m in self.estado.meses(tipo, sub) if cal.a_indice(m) <= cal.a_indice(self.origen)]

    def leer(self, tipo: str, mes: int, sub: str | None = None, columnas: list[str] | None = None) -> pd.DataFrame:
        if tipo == "etiquetas":
            return self.etiquetas(mes)
        self._chequear(mes, tipo)
        return self.estado.leer(tipo, mes, sub, columnas)

    def existe(self, tipo: str, mes: int, sub: str | None = None) -> bool:
        if tipo == "etiquetas":
            return cal.target_maduro(mes, self.origen) and self.estado.existe(tipo, mes)
        return cal.a_indice(mes) <= cal.a_indice(self.origen) and self.estado.existe(tipo, mes, sub)

    def etiquetas(self, mes: int) -> pd.DataFrame:
        if not cal.target_maduro(mes, self.origen):
            raise FugaTemporal(f"el target de {mes} madura en {cal.mes_madurez(mes)}, no en {self.origen}")
        return self.estado.leer("etiquetas", mes)

    def meses_etiquetados(self) -> list[int]:
        return [m for m in self.estado.meses("etiquetas") if cal.target_maduro(m, self.origen)]
