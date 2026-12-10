#!/usr/bin/env python3
"""Replay 2019 con la configuración de la caminata (sin decisiones de envío 2019).
Nuevo estado independiente. --hasta 202006 repite la evaluación; no abre julio.
Reejecutar con los mismos argumentos para continuar meses incompletos.
"""
from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path
from benchmark_final_2019 import snapshot
from churn4 import calendario as cal, ciclo, integracion as I, produccion as P
from churn4 import modelos_extendidos as M, stacking_general as S
from churn4.almacen import Estado
from churn4.config import cargar

BASE = Path('config/caminata_3sem_h6.toml')
CONFIG = Path('config/caminata_hist_3sem_h6.toml')
ORIGINAL = Path('../experimentos/00_original/estado')
ANTERIOR = Path('../experimentos/08_caminata_3sem_h6/estado')
RAIZ = Path('../experimentos/09_caminata_hist_3sem_h6')
DATOS = Path('../datos_originales')
HIST = cal.rango(201908, 201912)


def configurar(base, nueva):
    texto = base.read_text()
    cfg = cargar(base)
    if (cfg['produccion']['semillas'] != 3 or cfg['integracion']['hilos'] != 6
        or cfg['stacking_general']['modelos'] != ['v3','v4','v5']
        or cfg['stacking_general']['desde_produccion'] != 202001
        or cfg['integracion']['stacking_principal'] != 'contemporaneo'
        or not cfg['integracion']['activa'] or cfg['integracion'].get('replay_historico')
        or cfg['modelos_extendidos']['sombra']):
        raise ValueError('La configuración de origen no es la acordada')
    texto,n = re.subn(r'(?m)^desde_produccion[ \t]*=[ \t]*202001[^\n]*$', 'desde_produccion = 201908  # warm-up retrospectivo', texto)
    if n != 1 or texto.count('[integracion]\n') != 1:
        raise ValueError('Formato inesperado de configuración')
    texto = texto.replace('[integracion]\n', '[integracion]\nreplay_historico = true\n',1)
    if nueva.exists():
        if nueva.read_text() != texto: raise ValueError('Configuración histórica existente distinta')
    else:
        with nueva.open('x') as f: f.write(texto)
    nuevo = cargar(nueva)
    # Demostrar que las únicas modificaciones metodológicas son el inicio y la autorización del replay.
    import copy
    prueba = copy.deepcopy(nuevo)
    prueba['stacking_general']['desde_produccion'] = 202001
    prueba['integracion'].pop('replay_historico')
    prueba['_ruta'] = cfg['_ruta']
    if prueba != cfg: raise ValueError('Se modificaron otros parámetros')
    return nuevo


def enlazar(raiz, datos, mes):
    src=(datos/f'{mes}.csv').resolve(strict=True)
    if not src.is_file(): raise ValueError(f'No es archivo: {src}')
    dest=raiz/'input'/src.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() or dest.is_symlink():
        if not dest.is_file() or not dest.samefile(src): raise ValueError(f'Entrada incompatible: {dest}')
    else: dest.symlink_to(src)
    return dest


def preparar(a):
    if not (ANTERIOR/'integracion_config.json').is_file(): raise ValueError('Falta manifiesto de la caminata anterior')
    # Verificar que la configuración base y los HPO son exactamente los de enero-junio.
    I.verificar_config(Estado(ANTERIOR),cargar(BASE))
    for b in P.BASES:
        if P.elegido(Estado(ORIGINAL),b,201908) != P.elegido(Estado(ANTERIOR),b,202001):
            raise ValueError('HPO histórico distinto de la caminata anterior')
    cfg=configurar(BASE,CONFIG)
    if not RAIZ.exists():
        RAIZ.mkdir()
        e=snapshot(ORIGINAL,RAIZ/'estado',201908,cfg)
        if e.meses('crudo') != cal.rango(201901,201907) or e.meses('etiquetas') != cal.rango(201901,201905):
            raise RuntimeError('Snapshot inicial incompleto')
        if any(j>=201908 for b in ('v3','v4','v5','promedio_general') for j in e.meses('scores',b)):
            raise RuntimeError('Snapshot contiene scores no admitidos')
        if list((e.raiz/'decisiones').glob('*.json')): raise RuntimeError('Snapshot contiene decisiones')
        I.verificar_config(e,cfg)
    else:
        if not (RAIZ/'estado/integracion_config.json').is_file():
            raise RuntimeError('Preparación incompleta: revisar destino; no se sobrescribe')
        e=Estado(RAIZ/'estado'); I.verificar_config(e,cfg)
    return e,cfg


def validar_historia(e,cfg,mes):
    for b in ('v3','v4','v5'):
        if S._meta(e,cfg,b,mes,mes) is None: raise RuntimeError(f'Score histórico faltante: {b} {mes}')
    if not e.existe('scores',mes,I.NOMBRE): raise RuntimeError(f'Promedio histórico faltante: {mes}')
    meta=json.loads(P._ruta_meta(e,I.NOMBRE,mes).read_text())
    if meta['tipo']!='replay': raise RuntimeError(f'Promedio histórico incompatible: {mes}')


def ejecutar(hasta):
    e,cfg=preparar(hasta)
    for mes in cal.rango(201908,hasta):
        historico=mes<=201912
        log=e.raiz/'logs'/f'{"replay" if historico else "ciclo"}_{mes}.json'
        if log.exists():
            if historico: validar_historia(e,cfg,mes)
            else:
                r=json.loads(log.read_text())
                if r['mes']!=mes or not (RAIZ/'output'/f'churn_{mes}.csv').is_file():
                    raise RuntimeError(f'Ciclo incompleto {mes}')
            print(f'{mes}: ya completado',flush=True); continue
        # No avanzar si hay archivos futuros, incluso de una ejecución interrumpida distinta.
        if any(j>mes for j in e.meses('crudo')) or any(p.stem.isdigit() and int(p.stem)>mes for p in (RAIZ/'input').glob('*.csv')):
            raise RuntimeError(f'Hay información futura en el estado/entrada de {mes}')
        src=enlazar(RAIZ,DATOS,mes)
        t=time.perf_counter(); print(f'{mes}: {"replay histórico" if historico else "caminata integrada"}',flush=True)
        if historico:
            info=ciclo.procesar_datos(e,cfg,mes,src)
            if not info['ventana']['completa']: raise RuntimeError('Ventana histórica incompleta')
            modelos={b:P.modelo_base(e,cfg,b,mes,6,replay_historico=True) for b in P.BASES}
            modelos['v5']=M.modelo_base(e,e,cfg,'v5',mes,6,replay_historico=True)
            P.promedio(e,cfg,mes); I.promedio(e,cfg,mes)
            validar_historia(e,cfg,mes)
            r={'mes':mes,'tipo':'replay','ventana':info['ventana'],'modelos':modelos,'segundos':round(time.perf_counter()-t,3)}
            tmp=log.with_suffix('.tmp'); tmp.write_text(json.dumps(r,indent=2)); tmp.replace(log)
            print(f'{mes}: scores guardados, {r["segundos"]:.1f} s',flush=True)
        else:
            esperado=cal.rango(max(201908,cal.sumar(mes,-7)),cal.sumar(mes,-2))
            r=ciclo.ciclo_mensual(e,cfg,mes,src,RAIZ/'output',6)
            st=r['stacking']['modos']['contemporaneo']
            if not st['activo'] or st['meses']!=esperado:
                raise RuntimeError(f'Stacking no coincide con la historia prevista: {st}, esperado {esperado}')
            print(f'{mes}: {r["decision"]["envios"]} contactos; stacking {st["meses"]}; {r["segundos"]["total"]:.1f} s',flush=True)
    print(f'Completado hasta {hasta}: {RAIZ.resolve()}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hasta',type=int,choices=[201912,202001,202002,202003,202004,202005,202006],default=201912)
    ejecutar(p.parse_args().hasta)
