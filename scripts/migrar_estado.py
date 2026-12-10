#!/usr/bin/env python3
"""Copia independiente de una caminata terminada hasta junio. Nunca mueve el origen."""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from churn4 import calendario as cal, integracion as I, modelos_extendidos as M, longitudinal as L
from churn4.almacen import Estado
from churn4.config import cargar, huella
from churn4.ingesta import leer_esquema

ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'config/caminata_hist_3sem_h6.toml'
CUTOFF=202006

def copiar(src,dst):
    src=Path(src); dst=Path(dst)
    if not src.is_file() or dst.exists() or dst.is_symlink():
        raise ValueError(f'Copia no segura: {src} -> {dst}')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if sys.platform=='darwin':
        r=subprocess.run(['cp','-c',str(src),str(dst)],capture_output=True)
        if r.returncode==0: return
        if dst.exists(): dst.unlink()  # solo dentro del destino nuevo
    shutil.copy2(src,dst)

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def revisar(arbol):
    for p in arbol.rglob('*'):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError(f'Enlace o archivo especial en estado/output: {p}')

def validar(raiz, corte=CUTOFF):
    raiz=Path(raiz); epath=raiz/'estado'
    if not (epath/'integracion_config.json').is_file(): raise ValueError('Falta manifiesto')
    e=Estado(epath); cfg=cargar(CFG); I.verificar_config(e,cfg)
    if e.meses('crudo')!=cal.rango(201901,corte) or e.meses('etiquetas')!=cal.rango(201901,cal.sumar(corte,-2)):
        raise ValueError('Historia de datos/targets incompleta o futura')
    for m in cal.rango(202001,corte):
        log=json.loads((epath/'logs'/f'ciclo_{m}.json').read_text())
        if log['mes']!=m or not log['stacking']['activo'] or not (raiz/'output'/f'churn_{m}.csv').stat().st_size:
            raise ValueError(f'Ciclo incompleto {m}')
    for m in cal.rango(201908,201912):
        if not (epath/'logs'/f'replay_{m}.json').is_file(): raise ValueError(f'Falta replay {m}')
    for v in ('v3','v4'):
        if json.loads((epath/'hpo'/v/'elegido.json').read_text())!=json.loads((ROOT/'config/hpo'/v/'elegido.json').read_text()):
            raise ValueError(f'HPO distinto del entregado: {v}')
    spec=M.cargar_spec(cfg); seleccion,_=L.seleccionar(leer_esquema(e),spec)
    cache=huella('longitudinal',L.VERSION,cfg['roturas'],cfg['columnas'],cfg['calendario']['primer_mes'],spec,seleccion,M.identidad_fuente(e))
    if not e.existe('longitudinal',corte,cache): raise ValueError(f'No se encuentra la caché longitudinal esperada: {cache}')
    print(f'Estado y configuración compatibles hasta {corte}; caché longitudinal {cache}.')
    return e

def migrar(origen,datos):
    origen=Path(origen).resolve(strict=True); datos=Path(datos).resolve(strict=True)
    if origen==ROOT or ROOT in origen.parents or origen in ROOT.parents:
        raise ValueError('Origen y destino deben ser independientes')
    for n in ('input','output','estado'):
        p=ROOT/n
        if p.is_symlink() or not p.is_dir() or any(x.name!='.gitkeep' for x in p.iterdir()):
            raise ValueError(f'Destino no vacío: {p}. No se sobrescribe nada.')
    for n in ('estado','output'):
        if not (origen/n).is_dir() or (origen/n).is_symlink(): raise ValueError(f'Origen inválido: {n}')
        revisar(origen/n)
    if any(p.stem.isdigit() and int(p.stem)>CUTOFF for p in (origen/'input').glob('*.csv')):
        raise ValueError('El origen contiene meses futuros')
    # Todos los CSV originales quedan materializados dentro del proyecto.
    meses=cal.rango(201901,CUTOFF)
    for m in meses:
        p=datos/f'{m}.csv'; q=origen/'input'/p.name
        if not p.is_file(): raise ValueError(f'Falta {p}')
        if m>=201908 and (not q.is_file() or (not q.samefile(p) and digest(q)!=digest(p))):
            raise ValueError(f'Entrada histórica distinta: {q}')
    with tempfile.TemporaryDirectory(prefix='.migracion-',dir=ROOT) as tmp:
        t=Path(tmp)
        for n in ('estado','output'):
            print(f'Copiando {n}...',flush=True)
            shutil.copytree(origen/n,t/n,copy_function=copiar)
        (t/'input').mkdir()
        for m in meses: copiar((datos/f'{m}.csv').resolve(strict=True),t/'input'/f'{m}.csv')
        marker=t/'estado'/'.identidad_fuente.json'
        if not marker.exists():
            marker.write_text(json.dumps({'identidad':str((origen/'estado').resolve())},indent=2))
        validar(t)
        for m in cal.rango(202001,CUTOFF):
            name=f'churn_{m}.csv'
            if digest(origen/'output'/name)!=digest(t/'output'/name): raise ValueError(f'Entrega alterada {m}')
        for n in ('estado','output','input'):
            (t/n/'.gitkeep').touch()
        # Los únicos archivos retirados son placeholders de la distribución nueva.
        hechos=[]
        try:
            for n in ('estado','output','input'):
                p=ROOT/n
                if any(x.name!='.gitkeep' for x in p.iterdir()): raise ValueError(f'Destino dejó de estar vacío: {p}')
                if (p/'.gitkeep').exists(): (p/'.gitkeep').unlink()
                p.rmdir()
                try: (t/n).rename(p)
                except BaseException:
                    p.mkdir(); (p/'.gitkeep').touch(); raise
                hechos.append(n)
        except BaseException:
            for n in reversed(hechos):
                (ROOT/n).rename(t/n); (ROOT/n).mkdir(); (ROOT/n/'.gitkeep').touch()
            raise
    print('Migración completa. Los seis CSV oficiales coinciden byte a byte. El origen no se modificó.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--origen',type=Path,required=True); p.add_argument('--datos',type=Path,required=True); a=p.parse_args(); migrar(a.origen,a.datos)
