"""Ciclo mensual: datos (ingesta, target, roturas, features) y modelos, envío, entrega y reporte, con tiempos."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

from . import calendario as cal
from . import features, ingesta, roturas, target
from .almacen import Estado

ETAPAS = ["ingesta", "target", "roturas", "features", "modelos", "prediccion", "stacking", "seleccion",
          "entrega", "reporte"]


class Cronometro:
    def __init__(self):
        self.seg: dict[str, float] = {}

    @contextmanager
    def __call__(self, etapa: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.seg[etapa] = round(self.seg.get(etapa, 0.0) + time.perf_counter() - t0, 3)


def procesar_datos(estado: Estado, cfg: dict, mes: int, ruta_input: Path, construir_features: bool = True) -> dict:
    cron = Cronometro()
    t0 = time.perf_counter()
    with cron("ingesta"):
        rep = ingesta.ingerir(estado, cfg, ruta_input, mes)
    with cron("target"):
        madurados = target.actualizar(estado, cfg, hasta=mes)
    with cron("roturas"):
        diag = roturas.diagnosticar_y_tratar(estado, cfg, mes, rep)
    info = {"mes": mes, "ingesta": {k: rep[k] for k in ("filas", "faltantes", "nuevas_ignoradas",
                                                         "prohibidas_descartadas", "escritura")},
            "no_convertibles": len(rep["no_convertibles"]),
            "targets_madurados": madurados,
            "roturas": diag["nivel"].value_counts().to_dict(),
            "roturas_confirmadas": diag.index[diag["nivel"] == "confirmada"].tolist(),
            "tratamientos": diag.loc[diag["tratamiento"] != "ninguno", "tratamiento"].to_dict()}
    c = cfg["calendario"]
    if construir_features and cal.a_indice(mes) >= cal.a_indice(c["primer_mes_prediccion"]):
        ventana = cal.verificar_ventana(mes, set(estado.meses("etiquetas")), c["ventana_desde"], c["ventana_hasta"])
        info["ventana"] = ventana
        if not ventana["completa"]:
            estado.log_evento("ventana_incompleta", ventana)
        with cron("features"):
            for variante in cfg["features"]["variantes"]:
                for t in ventana["efectivos"] + [mes]:
                    features.construir(estado, cfg, variante, t, c["origen_listas_produccion"], mes)
    info["segundos"] = cron.seg | {"total": round(time.perf_counter() - t0, 3)}
    (estado.raiz / "logs" / f"ciclo_datos_{mes}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False,
                                                                           default=str))
    return info


def ciclo_mensual(estado: Estado, cfg: dict, mes: int, ruta_input: Path, carpeta_salida: Path,
                  hilos: int | None = None) -> dict:
    """Ciclo completo de un mes: datos, v3 y v4, promedio, stacking, decisión de envío, entrega y reporte.
    Lo ya guardado (datos tratados, scores, decisiones) se reutiliza sin recalcular."""
    from . import produccion as P, stacking, integracion as I
    if I.activo(cfg, mes):
        fijados = cfg['integracion'].get('hilos')
        if fijados is not None:
            if type(fijados) is not int or fijados < 1 or (hilos is not None and hilos != fijados):
                raise ValueError('Cantidad de hilos incompatible con la configuración integrada')
            hilos = fijados
        I.verificar_config(estado, cfg)
    t0 = time.perf_counter()
    info = procesar_datos(estado, cfg, mes, ruta_input)
    cron = Cronometro()
    cron.seg = {k: v for k, v in info["segundos"].items() if k != "total"}
    if not P.desarrollo_listo(estado, cfg):
        with cron("desarrollo"):
            for b in P.BASES:
                P.scores_desarrollo(estado, cfg, b, hilos)
    modelos = {}
    with cron("modelos"):
        for b in P.BASES:
            modelos[b] = P.modelo_base(estado, cfg, b, mes, hilos)
        extras = I.extras(cfg, mes)
        if extras:
            from . import modelos_extendidos as E
            if len(set(extras)) != len(extras) or not set(extras) <= set(E.MODELOS):
                raise ValueError("modelos sombra inválidos")
            for b in extras:
                modelos[b] = E.modelo_base(estado, estado, cfg, b, mes, hilos,
                                            retrospectivo=mes < E.DESDE_PRODUCCION)
    with cron("stacking"):
        P.promedio(estado, cfg, mes)
        st = I.puntuar(estado, cfg, mes) if I.activo(cfg, mes) else stacking.puntuar(estado, cfg, mes)
    with cron("seleccion"):
        decision = I.decidir(estado, cfg, mes, st) if I.activo(cfg, mes) else P.decidir_envio(estado, cfg, mes)
    with cron("entrega"):
        entrega = P.entregar(estado, cfg, mes, carpeta_salida)
    with cron("reporte"):
        rep = P.actualizar_reporte(estado, cfg, mes)
    ruta_dashboard = None
    try:
        import shutil
        from . import dashboard
        with cron("dashboard"):
            # Un tablero por mes, con lo que se sabía al procesarlo (hasta=mes): queda como registro de cada entrega
            # y no se pisa con los meses siguientes. dashboard.html y monitoreo.csv son copias del último.
            foto = dashboard.generar(estado, cfg, carpeta_salida / "tableros" / f"dashboard_{mes}.html", hasta=mes)
            shutil.copyfile(foto, carpeta_salida / "dashboard.html")
            shutil.copyfile(foto.with_name(f"monitoreo_{mes}.csv"), carpeta_salida / "monitoreo.csv")
            ruta_dashboard = str(foto)
    except Exception as e:                       # noqa: BLE001  el dashboard nunca frena la entrega
        estado.log_evento("dashboard_fallo", {"mes": mes, "error": repr(e)})
    out = {"mes": mes, "ventana": info.get("ventana"), "modelos": modelos, "stacking": st, "decision": decision,
           "entrega": entrega, "dashboard": ruta_dashboard,
           "segundos": cron.seg | {"detalle_modelos": {b: m.get("segundos", {}) for b, m in modelos.items()},
                                   "total": round(time.perf_counter() - t0, 3)},
           "meses_en_reporte": sorted(set(rep["mes"].astype(int))) if len(rep) else []}
    (estado.raiz / "logs" / f"ciclo_{mes}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False,
                                                                      default=str))
    return out
