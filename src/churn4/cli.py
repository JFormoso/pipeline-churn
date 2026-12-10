"""Línea de comandos.

  churn4 caminata-datos --desde 201901 --hasta 201907     procesa los datos (ingesta, target, roturas, features)
  churn4 importar-hiperparametros --desde <carpeta hpo>   copia elegido.json de v3 y v4 de una búsqueda ya hecha
  churn4 hpo-baja1 --variante v3                          (opcional) búsqueda, etapa 1: opción de BAJA+1
  churn4 hpo --variante v3 --baja1-fija                   (opcional) búsqueda, etapa 2: 40 trials
  churn4 caminata --desde 201908 --hasta 202007           ciclo mensual completo, mes a mes
  churn4 mes --mes 202008                                 ciclo mensual completo de un mes
  churn4 dashboard                                        regenera output/dashboard.html con lo ya guardado
  churn4 dashboard --mes 202001 202002                    tableros de esos meses, con lo que se sabía en cada uno
  churn4 calendario --mes 202001                          ventana y madurez de un mes
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from . import calendario as cal
from . import ciclo
from .almacen import Estado
from .config import RAIZ, cargar


def _rutas(cfg: dict, args) -> tuple[Path, Path, Estado]:
    base = Path(args.raiz) if args.raiz else RAIZ
    return base / cfg["rutas"]["input"], base / cfg["rutas"]["output"], Estado(base / cfg["rutas"]["estado"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="churn4", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--raiz", default=None, help="carpeta que contiene input/ y estado/ (por defecto, el proyecto)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calendario"); p.add_argument("--mes", type=int, required=True)
    p = sub.add_parser("caminata-datos", help="solo datos: ingesta, target, roturas y features")
    p.add_argument("--desde", type=int, required=True); p.add_argument("--hasta", type=int, required=True)
    p = sub.add_parser("importar-hiperparametros", help="copia <carpeta>/v3/elegido.json y v4/elegido.json")
    p.add_argument("--desde", required=True)
    p = sub.add_parser("hpo-baja1", help="búsqueda, etapa 1: opción de BAJA+1 con configuración por defecto")
    p.add_argument("--variante", required=True); p.add_argument("--hilos", type=int, default=None)
    p = sub.add_parser("hpo", help="búsqueda, etapa 2: hiperparámetros con la opción de BAJA+1 elegida")
    p.add_argument("--variante", required=True); p.add_argument("--trials", type=int, default=None)
    p.add_argument("--hilos", type=int, default=None)
    p.add_argument("--baja1-fija", action="store_true", help="usa la opción elegida por hpo-baja1")
    p = sub.add_parser("mes", help="ciclo mensual completo de un mes")
    p.add_argument("--mes", type=int, required=True); p.add_argument("--hilos", type=int, default=None)
    p = sub.add_parser("caminata", help="ciclo mensual completo, mes a mes")
    p.add_argument("--desde", type=int, required=True); p.add_argument("--hasta", type=int, required=True)
    p.add_argument("--hilos", type=int, default=None)
    p = sub.add_parser("dashboard", help="regenera output/dashboard.html y output/monitoreo.csv desde estado/")
    p.add_argument("--mes", type=int, nargs="+", default=None,
                   help="genera output/tableros/dashboard_<mes>.html con lo que se sabía en cada mes")
    args = ap.parse_args(argv)
    cfg = cargar(args.config)
    c = cfg["calendario"]

    if args.cmd == "calendario":
        m = args.mes
        print(json.dumps({"mes": m, "ventana": cal.ventana_entrenamiento(m, c["ventana_desde"], c["ventana_hasta"]),
                          "target_madura_en": cal.mes_madurez(m),
                          "ultimo_target_maduro": cal.sumar(m, -2)}, indent=1))
        return
    entrada, salida, estado = _rutas(cfg, args)

    if args.cmd == "dashboard":
        from . import dashboard
        if not args.mes:
            print(dashboard.generar(estado, cfg, salida / "dashboard.html"))
        for m in args.mes or []:      # sirve para rehacer los tableros de una caminata ya corrida sin reentrenar
            print(dashboard.generar(estado, cfg, salida / "tableros" / f"dashboard_{m}.html", hasta=m))
        return

    if args.cmd == "importar-hiperparametros":
        origen = Path(args.desde)
        for v in cfg["features"]["variantes"]:
            src = origen / v / "elegido.json"
            if not src.exists():
                raise SystemExit(f"No encuentro {src}")
            e = json.loads(src.read_text())
            if e.get("disponible_desde") != cfg["hpo"]["origen"] or e.get("folds") != cfg["hpo"]["folds"]:
                raise SystemExit(f"{src} no corresponde a la búsqueda declarada en [hpo] (origen y folds)")
            dst = estado.raiz / "hpo" / v
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / "elegido.json")
            for extra in ("baja1_elegida.json", "baja1.csv", "trials.csv"):
                if (origen / v / extra).exists():
                    shutil.copy2(origen / v / extra, dst / extra)
            print(f"{v}: trial {e['trial']}, BAJA+1 {e['opcion_baja1']}, {e['arboles']} árboles -> {dst}")
        return

    if args.cmd in ("hpo", "hpo-baja1"):
        from . import hpo
        if cfg["hpo"]["origen"] not in estado.meses("tratado"):
            raise SystemExit(f"Primero procesá los datos hasta {cfg['hpo']['origen']} (churn4 caminata-datos)")
        if args.cmd == "hpo-baja1":
            r = hpo.elegir_baja1(estado, cfg, args.variante, args.hilos)
            print(json.dumps({k: r[k] for k in ("opcion_baja1", "tabla")}, indent=1, default=float))
        else:
            fija = None
            if args.baja1_fija:
                ruta = estado.raiz / "hpo" / args.variante / "baja1_elegida.json"
                if not ruta.exists():
                    raise SystemExit("Corré antes: churn4 hpo-baja1 --variante " + args.variante)
                fija = json.loads(ruta.read_text())["opcion_baja1"]
            df = hpo.buscar(estado, cfg, args.variante, args.trials or cfg["hpo"]["trials"], args.hilos, fija)
            print(df.head(10).to_string(index=False))
        return

    if args.cmd in ("mes", "caminata"):
        meses = [args.mes] if args.cmd == "mes" else cal.rango(args.desde, args.hasta)
        for m in meses:
            if cal.a_indice(m) < cal.a_indice(c["primer_mes_prediccion"]):
                raise SystemExit(f"el ciclo de modelos empieza en {c['primer_mes_prediccion']}")
            r = ciclo.ciclo_mensual(estado, cfg, m, entrada / f"{m}.csv", salida, args.hilos)
            d, s = r["decision"], r["segundos"]
            como = f"{d['estrategia']}, ranking {d['scores']}"
            if d.get('umbral') is not None:
                como += f", umbral {d['umbral']}"
            elif 'fraccion' in d:
                como += f", fracción {d['fraccion']:.4f} con {d['meses_usados']}"
            print(f"{m}: enviar {d['envios']:,} de {d['clientes']:,} ({como}) | modelos {s.get('modelos', 0):.0f} s"
                  f" | total {s['total']:.0f} s")
        return

    for m in cal.rango(args.desde, args.hasta):
        info = ciclo.procesar_datos(estado, cfg, m, entrada / f"{m}.csv")
        conf = info["roturas_confirmadas"]
        print(f"{m}: {info['ingesta']['filas']:,} filas | targets madurados {info['targets_madurados']} | "
              f"roturas {info['roturas']} | confirmadas {conf[:6]}{'...' if len(conf) > 6 else ''} | "
              f"{info['segundos']['total']:.1f} s")


if __name__ == "__main__":
    main()
