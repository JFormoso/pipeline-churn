"""Orquestación opcional del ensamble y política de envíos desde 202001.

El promedio histórico de v3/v4 es un proxy explícito durante el arranque.
No se usa para ajustar el metamodelo. Las variantes de stacking en sombra
no intervienen en la decisión ni permiten cambiar la configuración a posteriori.
"""
from __future__ import annotations

import json
import numpy as np

from . import calendario as cal, produccion as P, stacking_general as S
from . import prevalencia as PR, envios_robustos as E
from .config import huella

NOMBRE = 'promedio_general'

def principal(cfg):
    modo = cfg.get('integracion', {}).get('stacking_principal', 'temporal')
    if modo not in ('contemporaneo', 'temporal'):
        raise ValueError('Stacking principal debe ser adaptativo: contemporaneo o temporal')
    return modo



def activo(cfg, mes):
    c = cfg.get('integracion', {})
    if not c.get('activa', False):
        return False
    desde = cfg['stacking_general']['desde_produccion']
    esperado = 201908 if c.get('replay_historico', False) else 202001
    if desde != esperado:
        raise ValueError('Corte de stacking incompatible con la modalidad histórica')
    # El replay solo genera scores; las decisiones evaluadas empiezan en 2020.
    return mes >= 202001


def verificar_config(estado, cfg):
    """Fijar reglas y procedencia HPO antes de puntuar el primer mes nuevo."""
    from . import modelos_extendidos as M
    modelos = cfg['stacking_general']['modelos']
    extras(cfg, 202001)
    principal(cfg)
    if type(cfg['produccion']['semillas']) is not int or cfg['produccion']['semillas'] < 1:
        raise ValueError('Cantidad de semillas inválida')
    if cfg['features'].get('rezago_rotura_por_cliente', False):
        raise ValueError('La recuperación experimental debe estar desactivada')
    partes = {k: cfg[k] for k in ('columnas','calendario','roturas','features','lgbm_fijos',
                                   'produccion','ganancia','respaldo','stacking_general','prevalencia','envios_robustos','integracion')}
    partes['modelos_extendidos'] = cfg.get('modelos_extendidos', {})
    if 'v5' in modelos or 'v5' in extras(cfg, 202001):
        partes['longitudinal'] = M.cargar_spec(cfg)
    partes['hpo_elegido'] = {b: P.elegido(estado, b, 202001) for b in P.BASES}
    ruta = estado.raiz / 'integracion_config.json'
    texto = json.dumps({'version': 1, 'huella': huella(partes), 'config': partes},
                       indent=1, sort_keys=True, allow_nan=False)
    if ruta.exists():
        if json.loads(ruta.read_text()) != json.loads(texto):
            raise RuntimeError('Configuración integrada incompatible: usar estado independiente')
    else:
        tmp = ruta.with_suffix('.tmp'); tmp.write_text(texto); tmp.replace(ruta)


def extras(cfg, mes):
    sombra = cfg.get('modelos_extendidos', {}).get('sombra', [])
    if not activo(cfg, mes):
        return sombra
    modelos = cfg['stacking_general']['modelos']
    if not set(modelos) <= {'v3','v4','v5','v6b'} or len(modelos) != len(set(modelos)) or len(modelos) < 2:
        raise ValueError('Modelos de integración inválidos')
    return list(dict.fromkeys([*sombra, *(b for b in modelos if b not in P.BASES)]))


def promedio(estado, cfg, mes):
    _, modelos, _ = S._config(cfg, 'temporal')
    ss = [S._leer(estado, cfg, b, mes, mes) for b in modelos]
    if any(s is None for s in ss):
        raise RuntimeError('Faltan scores de producción para el promedio general')
    ids = ss[0].index
    if any(len(s) != len(ids) or not ids.isin(s.index).all() for s in ss):
        raise ValueError('Carteras distintas en promedio general')
    fuentes = [S._meta(estado, cfg, b, mes, mes)['huella'] for b in modelos]
    meta = dict(modelo=NOMBRE, mes=mes, tipo='replay' if S.replay_admitido(cfg, mes) else 'produccion', origen_decision=mes,
                componentes=list(modelos), huella=huella('promedio_general_v1', modelos, fuentes))
    if not P._ya_hecho(estado, NOMBRE, mes, meta):
        P._guardar(estado, cfg, NOMBRE, mes, ids.to_numpy(),
                   np.mean([s.reindex(ids).to_numpy() for s in ss], axis=0), meta)


def puntuar(estado, cfg, mes):
    if not activo(cfg, mes):
        raise ValueError('Integración inactiva')
    promedio(estado, cfg, mes)
    diag = PR.registrar(estado, cfg, mes)
    # Las variantes en sombra no intervienen en el envío.
    modo_principal = principal(cfg)
    modos = ('contemporaneo', 'contemporaneo_robusto', 'temporal', 'robusto')
    resultados = {m: S.puntuar(estado, cfg, mes, m) for m in modos}
    return dict(activo=resultados[modo_principal]['activo'], principal=modo_principal, modos=resultados,
                ultimo_target=diag[-1] if diag else None)


def decidir(estado, cfg, mes, st):
    # No mezclar curvas de rankings distintos. Usar proxy v3/v4 hasta contar
    # con la ventana adaptativa completa del nuevo promedio.
    n = cfg['envios_robustos']['meses_adaptativa']
    propios = [j for j in estado.vista(mes).meses('scores', NOMBRE)
               if j >= cfg['stacking_general']['desde_produccion'] and cal.target_maduro(j, mes)]
    ref = NOMBRE if len(propios) >= n else 'promedio'
    modo_principal = principal(cfg)
    if st['principal'] != modo_principal:
        raise ValueError('Stacking principal incompatible con la decisión')
    ranking = 'stacking_general_'+modo_principal if st['activo'] else NOMBRE
    # No habilitar un tope sin una regla independiente validada.
    if cfg['envios_robustos']['politica_stacking'] != 'umbral':
        raise ValueError('Integración: solo umbral hasta validar alerta independiente')
    d = E.decidir(estado, cfg, mes, ranking, stacking_activo=st['activo'],
                  ranking_referencia=ref, permitir_desarrollo=(ref=='promedio'))
    d['referencia_arranque'] = ref == 'promedio'
    d['estrategia'] = ('general_umbral' if st['activo'] else 'general_respaldo_'+d['estrategia'])
    d['envios_referencia'] = d['envios_referencias']['adaptativa']
    a = d['referencias']['adaptativa']
    d['fraccion_referencia'] = a['fraccion'] if a else None
    d['meses_referencia'] = a['meses'] if a else []
    d['ultimo_target'] = st['ultimo_target']
    d['stacking_principal'] = modo_principal
    d['envios_stacking_sombra'] = {}
    g = cfg['ganancia']; umbral = -g['error']/(g['acierto']-g['error'])
    d['umbral'] = umbral if st['activo'] else None
    for modo in st['modos']:
        if modo != modo_principal and st['modos'][modo]['activo']:
            sc = estado.vista(mes).leer('scores', mes, 'stacking_general_'+modo)
            d['envios_stacking_sombra'][modo] = int((sc['score'] >= umbral).sum())
    d['huella_politica'] = huella('integracion_v2', cfg['integracion'], cfg['stacking_general'], cfg['prevalencia'],
                                 cfg['envios_robustos'], cfg['ganancia'])
    ruta = estado.raiz / 'decisiones' / f'{mes}.json'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(d, indent=1, sort_keys=True, allow_nan=False)
    if ruta.exists():
        if json.loads(ruta.read_text()) != json.loads(texto):
            raise RuntimeError(f'Decisión incompatible: {ruta}; usar estado independiente')
    else:
        tmp = ruta.with_suffix('.tmp'); tmp.write_text(texto); tmp.replace(ruta)
    return d
