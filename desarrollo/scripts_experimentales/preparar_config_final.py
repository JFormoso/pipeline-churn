#!/usr/bin/env python3
"""Construye una configuración candidata/final a partir de los fragmentos locales.
No modifica configuraciones existentes ni inicia la caminata.
"""
import argparse
import re
import tomllib
from pathlib import Path


def preparar(base, salida, hilos=None):
    carpeta=Path(base).resolve().parent
    fragmentos=[Path(base),*(carpeta/n for n in ('stacking_experimental.toml','envios_experimental.toml','integracion_experimental.toml'))]
    texto='\n\n'.join(p.read_text().rstrip() for p in fragmentos)+'\n'
    # Sustituir exclusivamente semillas dentro de [produccion], no HPO.
    pat=r'(?ms)(^\[produccion\][^\S\n]*\n)(.*?)(?=^\[|\Z)'
    m=re.search(pat,texto)
    if not m: raise ValueError('Falta [produccion]')
    bloque,n=re.subn(r'(?m)^semillas\s*=\s*\d+[^\n]*$', 'semillas = 3  # ensamble fijo por modelo', m[2])
    if n!=1: raise ValueError('Se esperaba una sola clave semillas')
    texto=texto[:m.start(2)]+bloque+texto[m.end(2):]
    if hilos is not None:
        texto=texto.replace('[integracion]\n','[integracion]\nhilos = '+str(hilos)+'\n',1)
    cfg=tomllib.loads(texto)
    if (cfg['produccion']['semillas']!=3 or not cfg['integracion']['activa'] or
            cfg['integracion']['stacking_principal']!='contemporaneo' or
            cfg['stacking_general']['modelos']!=['v3','v4','v5'] or
            cfg['stacking_general']['desde_produccion']!=202001 or
            cfg['modelos_extendidos']['sombra'] or
            cfg['features'].get('rezago_rotura_por_cliente',False) or
            cfg['envios_robustos']['politica_stacking']!='umbral' or
            cfg['envios_robustos']['politica_respaldo']!='adaptativa'):
        raise ValueError('Configuración distinta de las decisiones acordadas')
    if cfg['integracion'].get('hilos')!=hilos: raise ValueError('Hilos no fijados correctamente')
    salida=Path(salida)
    if salida.resolve().parent!=carpeta: raise ValueError('Guardar junto a longitudinal.toml')
    with salida.open('x') as f: f.write(texto)
    print(f'{salida}: 3 semillas, contemporáneo principal, hilos {hilos or "pendientes"}')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',default='config/experimental.toml')
    ap.add_argument('--salida',default='config/candidato_final.toml')
    ap.add_argument('--hilos',type=int,choices=(6,8))
    a=ap.parse_args(); preparar(a.base,a.salida,a.hilos)
