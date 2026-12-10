"""Referencias de envío y política experimental; no modifica producción.

Los scores de desarrollo solo se permiten explícitamente para el respaldo,
no para entrenar el stacking. La serie histórica debe corresponder al ranking
actual o ser declarada explícitamente como proxy.
"""
from __future__ import annotations

import json
import numpy as np

from . import calendario as cal, prevalencia as pr, produccion as P
from .almacen import FugaTemporal


def _leer(estado, cfg, nombre, j, origen, permitir_desarrollo=False):
    ruta = P._ruta_meta(estado, nombre, j)
    if not ruta.exists() or not estado.existe('scores', j, nombre):
        raise RuntimeError(f'score incompleto: {nombre} {j}')
    meta = json.loads(ruta.read_text())
    if (meta.get('mes') != j or not meta.get('huella')
            or meta.get('tipo') not in ('produccion', 'desarrollo', 'replay')
            or meta.get('origen_decision', j) > j
            or (meta.get('origen_lista') is not None and meta['origen_lista'] > j)
            or not all(cal.target_maduro(t, j) for t in meta.get('meses_entrenamiento', []))):
        raise FugaTemporal(f'procedencia inválida: {nombre} {j}')
    if meta['tipo'] == 'desarrollo' and not permitir_desarrollo:
        return None, meta
    if meta['tipo'] == 'replay':
        from .stacking_general import replay_admitido
        if not replay_admitido(cfg, j) or nombre != 'promedio_general':
            return None, meta
    d = estado.vista(origen).leer('scores', j, nombre)
    col = cfg['columnas']['id']
    if (d.empty or d[col].isna().any() or not d[col].is_unique
            or not np.isfinite(d['score']).all()):
        raise ValueError(f'scores inválidos: {nombre} {j}')
    return d, meta


def _curva(estado, cfg, j, origen, d, fr):
    col = cfg['columnas']['id']
    et = estado.vista(origen).etiquetas(j)
    if (len(et) != len(d) or et[col].isna().any() or not et[col].is_unique
            or not et['clase_ternaria'].isin(pr.CLASES).all()
            or not et['madura_en'].eq(cal.mes_madurez(j)).all()):
        raise ValueError(f'etiquetas inválidas: {j}')
    y = et.set_index(col)['clase_ternaria'].reindex(d[col])
    if y.isna().any():
        raise ValueError(f'faltan etiquetas: {j}')
    orden = np.argsort(-d['score'].to_numpy(), kind='stable')
    g = cfg['ganancia']
    curva = np.r_[0., np.cumsum(np.where(y.eq('BAJA+2').to_numpy()[orden], g['acierto'], g['error']), dtype=float)]
    return curva[np.clip(np.rint(fr * len(d)).astype(int), 0, len(d))]


def _optimo(total, fr, w):
    # Mantiene el suavizado original para las fracciones positivas. Cero
    # compite como alternativa explícita sin suavizar su ganancia (0).
    suave = np.convolve(total[1:], np.ones(w)/w, mode='same')
    factibles = (total[1:] > 0) & (suave > 0)
    if not factibles.any():
        return 0.
    return float(fr[1:][np.argmax(np.where(factibles, suave, -np.inf))])


def referencias(estado, cfg, mes, nombre='promedio', *, permitir_desarrollo=False):
    c = cfg['envios_robustos']; r = cfg['respaldo']
    na, nr, w = c['meses_adaptativa'], c['meses_robusta'], r['suavizado_puntos']
    alpha = c['peso_intermedia_robusta']
    if not (1 <= na <= nr and 0 <= alpha <= 1 and 0 < r['paso'] <= r['max_fraccion'] <= 1):
        raise ValueError('configuración de referencias inválida')
    fr = np.r_[0., P.grilla(cfg)]
    if not 1 <= w <= len(fr)-1:
        raise ValueError('suavizado inválido')
    diag = {x['mes']: x for x in pr.diagnosticar(estado, cfg, mes)}
    hist = []
    for j in reversed(estado.vista(mes).meses('scores', nombre)):
        if not cal.target_maduro(j, mes):
            continue
        d, meta = _leer(estado, cfg, nombre, j, mes, permitir_desarrollo)
        if d is None:
            continue
        if j not in diag:
            raise RuntimeError(f'falta target maduro para {nombre} {j}')
        hist.append((j, _curva(estado, cfg, j, mes, d, fr), diag[j]['peso_robusto'], meta))
        if len(hist) == nr:
            break
    def una(n, robusta):
        h = hist[:n]
        if not h:
            return None
        pesos = [float(x[2] if robusta else 1.) for x in h]
        total = sum(p*x[1] for p,x in zip(pesos,h))
        return {'fraccion': _optimo(total, fr, w), 'meses': [x[0] for x in h],
                'pesos': pesos, 'tipos': [x[3]['tipo'] for x in h],
                'huellas': [x[3]['huella'] for x in h]}
    a,b = una(na,False),una(nr,True)
    return {'ranking_referencia': nombre, 'adaptativa': a, 'robusta': b,
            'intermedia': None if a is None else (1-alpha)*a['fraccion']+alpha*b['fraccion']}


def decidir(estado, cfg, mes, ranking, *, stacking_activo, ranking_referencia=None,
            permitir_desarrollo=False, alerta_calidad=False):
    """Devuelve una propuesta auditable, sin guardar ni entregar contactos.

    alerta_calidad debe provenir de un diagnóstico independiente, nunca de
    la discrepancia entre las cantidades de envíos. Por defecto no hay tope.
    """
    c = cfg['envios_robustos']
    if c['politica_stacking'] not in ('umbral', 'tope_superior') or c['politica_respaldo'] not in ('adaptativa','robusta','intermedia') or c['factor_tope'] < 1:
        raise ValueError('política inválida')
    sc, meta = _leer(estado, cfg, ranking, mes, mes)
    if sc is None:
        raise ValueError('ranking actual no es de producción')
    ref = referencias(estado, cfg, mes, ranking_referencia or ranking,
                      permitir_desarrollo=permitir_desarrollo)
    n = len(sc)
    a,b = ref['adaptativa'],ref['robusta']
    k = {'adaptativa': None if a is None else round(n*a['fraccion']),
         'robusta': None if b is None else round(n*b['fraccion']),
         'intermedia': None if a is None else round(n*ref['intermedia'])}
    umbral = None; tope = None
    if stacking_activo:
        if not sc['score'].between(0,1).all():
            raise ValueError('stacking fuera de [0,1]')
        g = cfg['ganancia']
        if not (g['error'] < 0 < g['acierto']):
            raise ValueError('ganancias inválidas')
        t = -g['error']/(g['acierto']-g['error'])
        umbral = int((sc['score'] >= t).sum()); final = umbral
        estrategia = 'umbral'
        if c['politica_stacking']=='tope_superior' and alerta_calidad and a is not None:
            tope = min(n, round(c['factor_tope']*max(k['adaptativa'],k['robusta'])))
            if final > tope:
                final = tope; estrategia = 'tope_superior_calidad'
    else:
        estrategia = c['politica_respaldo']; final = k[estrategia]
        if final is None:
            raise RuntimeError('sin referencia madura para el respaldo; preparar historia explícita')
    return {'mes':mes,'scores':ranking,'huella_score':meta['huella'],'clientes':n,
            'estrategia':estrategia,'envios':int(final),'envios_umbral':umbral,
            'envios_referencias':k,'referencias':ref,'alerta_calidad':bool(alerta_calidad),
            'tope_superior':tope,'sin_referencia':a is None,'referencia_proxy':ref['ranking_referencia'] != ranking}
