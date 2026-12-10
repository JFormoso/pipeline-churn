#!/usr/bin/env python3
"""Reconstrucción desde CSV históricos y HPO fijo, sin experimentos externos."""
from __future__ import annotations
import argparse, json, shutil, time, uuid
from pathlib import Path
from churn4 import calendario as cal, ciclo, integracion as I, produccion as P
from churn4 import modelos_extendidos as M, stacking_general as S
from churn4.almacen import Estado
from churn4.config import cargar
ROOT=Path(__file__).resolve().parents[1]

def inicializar(datos,hasta):
    datos=Path(datos).resolve(strict=True); cfg=cargar(ROOT/'config/caminata_hist_3sem_h6.toml')
    for n in ('input','estado','output'):
        p=ROOT/n
        if p.is_symlink() or not p.is_dir() or any(x.is_symlink() for x in p.rglob('*')):
            raise ValueError(f'Carpeta no autónoma: {p}')
    meses=cal.rango(201901,hasta)
    # La reconstrucción se ejecuta en un proyecto nuevo. Los archivos futuros permanecen en datos.
    for m in meses:
        if not (datos/f'{m}.csv').is_file(): raise ValueError(f'Falta {datos}/{m}.csv')
    epath=ROOT/'estado'; marker=epath/'.inicializacion.json'; ident=epath/'.identidad_fuente.json'
    if not marker.exists():
        for n in ('estado','input','output'):
            if any(x.name!='.gitkeep' for x in (ROOT/n).iterdir()): raise ValueError('Inicializar requiere carpetas vacías; no usar sobre una caminata existente')
        marker.write_text(json.dumps({'hasta':hasta}))
    elif json.loads(marker.read_text())!={'hasta':hasta}:
        raise ValueError('Reanudar con el mismo --hasta')
    if not ident.exists(): ident.write_text(json.dumps({'identidad':str(uuid.uuid4())}))
    e=Estado(epath)
    for b in P.BASES:
        dst=epath/'hpo'/b/'elegido.json'; src=ROOT/'config/hpo'/b/'elegido.json'
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists(): shutil.copy2(src,dst)
        elif json.loads(dst.read_text())!=json.loads(src.read_text()): raise ValueError('HPO incompatible')
    I.verificar_config(e,cfg)
    for m in meses:
        pre=m<201908; hist=201908<=m<=201912
        log=epath/'logs'/f'{"ciclo_datos" if pre else "replay" if hist else "ciclo"}_{m}.json'
        if log.is_file():
            if hist:
                for b in ('v3','v4','v5'):
                    if S._meta(e,cfg,b,m,m) is None: raise ValueError(f'Replay incompleto {m} {b}')
            elif not pre and not (ROOT/'output'/f'churn_{m}.csv').is_file(): raise ValueError(f'Entrega incompleta {m}')
            continue
        if any(x>m for x in e.meses('crudo')) or any(p.stem.isdigit() and int(p.stem)>m for p in (ROOT/'input').glob('*.csv')):
            raise ValueError(f'Información futura durante {m}')
        src=datos/f'{m}.csv'; dst=ROOT/'input'/src.name
        if not dst.exists():
            tmp=dst.with_suffix('.tmp'); shutil.copy2(src,tmp); tmp.replace(dst)
        else:
            from migrar_estado import digest
            if digest(src)!=digest(dst): raise ValueError(f'CSV distinto al reanudar: {dst}')
        print(f'Procesando {m}',flush=True); t=time.perf_counter()
        if pre or hist:
            info=ciclo.procesar_datos(e,cfg,m,dst)
            if hist:
                if m==201908 and not P.desarrollo_listo(e,cfg):
                    for b in P.BASES: P.scores_desarrollo(e,cfg,b,6)
                if not info['ventana']['completa']: raise ValueError('Ventana incompleta')
                modelos={b:P.modelo_base(e,cfg,b,m,6,replay_historico=True) for b in P.BASES}
                modelos['v5']=M.modelo_base(e,e,cfg,'v5',m,6,replay_historico=True)
                P.promedio(e,cfg,m); I.promedio(e,cfg,m)
                for b in modelos:
                    if S._meta(e,cfg,b,m,m) is None: raise ValueError('Replay inválido')
                tmp=log.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(mes=m,tipo='replay',ventana=info['ventana'],modelos=modelos,segundos=round(time.perf_counter()-t,3)),indent=2)); tmp.replace(log)
        else:
            r=ciclo.ciclo_mensual(e,cfg,m,dst,ROOT/'output',6)
            esperado=cal.rango(max(201908,cal.sumar(m,-7)),cal.sumar(m,-2))
            if not r['stacking']['activo'] or r['stacking']['modos']['contemporaneo']['meses']!=esperado: raise ValueError('Historia del stacking inesperada')
    if hasta>=202001:
        import sys
        sys.path.insert(0,str(ROOT)); import dashboard
        # Recuperar el tablero interno si el ciclo lo omitió por un fallo de presentación.
        if not (ROOT/'output/tableros'/f'monitoreo_{hasta}.csv').exists():
            from churn4 import dashboard as interno
            interno.generar(e,cfg,ROOT/'output/tableros'/f'dashboard_{hasta}.html',hasta=hasta)
        dashboard.escribir(ROOT,ROOT/'output/dashboard_caminata.html')
    marker.unlink(); print(f'Inicialización terminada hasta {hasta}.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--datos',type=Path,required=True); p.add_argument('--hasta',type=int,choices=list(range(202001,202007)),default=202006); a=p.parse_args(); inicializar(a.datos,a.hasta)
