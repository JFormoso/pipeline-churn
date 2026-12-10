"""Lectura de la configuración central (config/config.toml) y huella para invalidar estados."""
from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CONFIG_DEFAULT = RAIZ / "config" / "config.toml"


def cargar(ruta: Path | str | None = None) -> dict:
    ruta = Path(ruta) if ruta else CONFIG_DEFAULT
    with open(ruta, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_ruta"] = str(ruta)
    return cfg


def huella(*partes: dict) -> str:
    """Hash corto de las secciones de la config de las que depende un artefacto.
    Si cambian, el artefacto se considera incompatible y se regenera en otra carpeta."""
    texto = json.dumps(partes, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(texto.encode()).hexdigest()[:10]
