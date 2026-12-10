#!/usr/bin/env python3
"""Prueba de estrés de la política de envíos con rankings fijos y solo datos de 2019.
No entrena, no modifica estados ni etiquetas. Las simulaciones son independientes por origen.
"""
import argparse
from pathlib import Path
import tomllib
import numpy as np
import pandas as pd

HIST = (201905, 201906, 201908, 201909, 201910)
EVAL = (201908, 201909, 201910)
MESES = tuple(range(201901, 201911))
POLITICAS = ('actual_3', 'suma_hasta6', 'mediana_hasta6', 'ponderada_hasta6')


def idx(m):
    return m // 100 * 12 + m % 100 - 1


def ganancia(pos, k, acierto, error):
    # pos: posiciones positivas (1-based) en el ranking, ordenadas.
    tp = np.searchsorted(pos, k, side='right')
    return tp * acierto + (np.asarray(k) - tp) * error


def optimo(curva, grilla, w, robusto=True):
    suave = np.convolve(curva, np.ones(w)/w, mode='same')
    if not robusto:
        return float(grilla[np.argmax(suave)])
    # Cero contactos debe ser una opción. No seleccionar fracciones con
    # ganancia histórica agregada no positiva, aunque el suavizado sea positivo.
    elegibles = (grilla > 0) & (curva > 0) & (suave > 0)
    if not elegibles.any():
        return 0.0
    return float(grilla[np.argmax(np.where(elegibles, suave, -np.inf))])


def peso_mes(m, tasas, limite, peso):
    anteriores = [tasas[j] for j in sorted(tasas) if idx(j) < idx(m)][-6:]
    if len(anteriores) < 3 or np.median(anteriores) <= 0:
        return 1.0
    return peso if tasas[m] < limite*np.median(anteriores) else 1.0


def decidir(m, posiciones, n, tasas, grilla, w, acierto, error, limite, peso):
    # No consultar etiquetas o tasas del mes objetivo ni de meses inmaduros.
    maduros = [j for j in sorted(posiciones) if idx(j)+2 <= idx(m)]
    hist = maduros[-6:]
    if not hist:
        raise ValueError(f'No hay referencia madura para {m}')
    curvas = {j: ganancia(posiciones[j], np.rint(grilla*n[j]).astype(int), acierto, error) for j in hist}
    ult3 = maduros[-3:]
    # Baseline exacto: grilla sin cero, suavizado original.
    baseline = optimo(sum(curvas[j][1:] for j in ult3), grilla[1:], w, False)
    pesos = {j: peso_mes(j, {a:b for a,b in tasas.items() if idx(a)+2 <= idx(m)}, limite, peso) for j in hist}
    normal = optimo(sum(curvas.values()), grilla, w)
    mediana = float(np.median([optimo(curvas[j], grilla, w) for j in hist]))
    ponderada = optimo(sum(curvas[j]*pesos[j] for j in hist), grilla, w)
    return dict(zip(POLITICAS, (baseline, normal, mediana, ponderada))), hist, pesos


def cargar(estado, id_col):
    n, tasas, posiciones = {}, {}, {}
    for m in MESES:
        ruta = estado/'etiquetas'/f'{m}.parquet'
        df = pd.read_parquet(ruta, columns=[id_col, 'clase_ternaria', 'madura_en'])
        if df[id_col].isna().any() or df[id_col].duplicated().any():
            raise ValueError(f'IDs inválidos: {ruta}')
        if not df.clase_ternaria.isin(['BAJA+1','BAJA+2','CONTINUA']).all():
            raise ValueError(f'Clases inválidas: {ruta}')
        if df.madura_en.isna().any() or not df.madura_en.map(lambda x: idx(int(x)) == idx(m)+2).all():
            raise ValueError(f'Madurez inválida: {ruta}')
        y = df.set_index(id_col).clase_ternaria.eq('BAJA+2')
        n[m], tasas[m] = len(y), float(y.mean())
        if m in HIST:
            ruta = estado/'scores'/'promedio'/f'{m}.parquet'
            s = pd.read_parquet(ruta, columns=[id_col,'score']).set_index(id_col).score
            if s.index.has_duplicates or s.index.isna().any() or len(s)!=len(y) or not s.index.isin(y.index).all():
                raise ValueError(f'Poblaciones incompatibles: {ruta}')
            if not np.isfinite(s.to_numpy()).all():
                raise ValueError(f'Scores inválidos: {ruta}')
            orden = np.argsort(-s.to_numpy(dtype=float), kind='stable')
            posiciones[m] = np.flatnonzero(y.reindex(s.index).to_numpy()[orden])+1
        print(f'{m}: {n[m]:,} clientes, BAJA+2={100*tasas[m]:.4f}%', flush=True)
    return n, tasas, posiciones


def simular(m, shock, escenario, ret, replica, n, tasas, posiciones):
    # Mantiene los rankings. Se retira una muestra uniforme de positivos,
    # sin editar el parquet ni reconstruir trayectorias individuales.
    pp, rr = dict(posiciones), dict(tasas)
    afectados = [shock] if escenario == 'transitorio_recuperacion' else [j for j in MESES if idx(shock)<=idx(j)<=idx(m)]
    for j in afectados:
        originales = int(round(n[j]*tasas[j]))
        restantes = int(round(originales*ret))
        rr[j] = restantes/n[j]
        if j in pp:
            rng = np.random.default_rng(np.random.SeedSequence([20261209, m, j, replica]))
            pp[j] = np.sort(rng.choice(posiciones[j], size=restantes, replace=False))
    return pp, rr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--estado', type=Path, default=Path('../experimentos/00_original/estado'))
    p.add_argument('--config', type=Path, default=Path('config/experimental.toml'))
    p.add_argument('--salida', type=Path, default=Path('../experimentos/robustez_envios_2019'))
    p.add_argument('--replicas', type=int, default=30)
    p.add_argument('--limite', type=float, default=0.5)
    p.add_argument('--peso', type=float, default=0.25)
    a = p.parse_args()
    if a.salida.exists():
        raise FileExistsError(f'Ya existe {a.salida}; elegí otra --salida')
    if a.replicas<1 or not 0<a.limite<=1 or not 0<a.peso<=1:
        raise ValueError('Parámetros inválidos')
    with a.config.open('rb') as f: cfg = tomllib.load(f)
    r=cfg['respaldo']; w=r['suavizado_puntos']
    if r['meses']!=3: raise ValueError('La comparación requiere respaldo original de tres meses')
    grilla=np.r_[0.,np.arange(r['paso'],r['max_fraccion']+r['paso']/2,r['paso'])]
    acierto,error=cfg['ganancia']['acierto'],cfg['ganancia']['error']
    n,tasas,pos=cargar(a.estado,cfg['columnas']['id'])
    def decision(m, pp, rr):
        return decidir(m,pp,n,rr,grilla,w,acierto,error,a.limite,a.peso)
    esperado=pd.read_csv(a.estado/'reporte'/'ganancias.csv').set_index('mes')
    filas=[]
    for m in EVAL:
        normal,hist,_=decision(m,pos,tasas)
        k=round(normal['actual_3']*n[m])
        if k!=esperado.loc[m,'envios'] or not np.isclose(ganancia(pos[m],k,acierto,error),esperado.loc[m,'ganancia'],rtol=0,atol=.01):
            raise ValueError(f'No se reproduce el baseline de {m}')
        shock=hist[-1]
        print(f'{m}: baseline reproducido, simulando anomalía desde {shock}',flush=True)
        def registrar(escenario,ret,rep,pp,rr):
            fr, usados,pesos=decision(m,pp,rr)
            # El máximo es una métrica retrospectiva, jamás una entrada de la política.
            maximo=float(np.max(ganancia(pp[m],np.r_[0,pp[m]],acierto,error)))
            for pol,f in fr.items():
                k=round(f*n[m]); g=float(ganancia(pp[m],k,acierto,error))
                filas.append(dict(mes=m,escenario=escenario,retencion=ret,replica=rep,
                    mes_shock=shock if escenario!='normal' else '',politica=pol,fraccion=f,
                    envios=k,envios_sin_shock=round(normal[pol]*n[m]),
                    cambio_envios=k-round(normal[pol]*n[m]),ganancia=g,
                    ganancia_max_retro=maximo,perdida_vs_maximo=maximo-g,
                    tasa_objetivo=rr[m],meses_referencia=','.join(map(str,usados[-3:] if pol=='actual_3' else usados)),
                    peso_mes_shock=pesos[shock] if pol=='ponderada_hasta6' else 1.0))
        registrar('normal',1.,0,pos,tasas)
        for esc in ('transitorio_recuperacion','persistente'):
            for ret in (.75,.50,.25,.10):
                for rep in range(a.replicas):
                    pp,rr=simular(m,shock,esc,ret,rep,n,tasas,pos)
                    registrar(esc,ret,rep,pp,rr)
    df=pd.DataFrame(filas)
    claves=['mes','escenario','retencion','replica']
    base=df[df.politica.eq('actual_3')][claves+['ganancia']].rename(columns={'ganancia':'ganancia_actual'})
    df=df.merge(base,on=claves,validate='many_to_one')
    df['diferencia_vs_actual']=df.ganancia-df.ganancia_actual
    # Promedios por origen y simulación, no inferencia estadística entre clientes.
    res=df.groupby(['escenario','retencion','politica'],as_index=False).agg(
        ganancia_media=('ganancia','mean'), diferencia_media_vs_actual=('diferencia_vs_actual','mean'),
        peor_diferencia_vs_actual=('diferencia_vs_actual','min'), envios_medios=('envios','mean'),
        cambio_envios_medio=('cambio_envios','mean'), perdida_media_vs_maximo=('perdida_vs_maximo','mean'),
        n_escenarios=('ganancia','size'))
    a.salida.mkdir(parents=True,exist_ok=False)
    df.to_csv(a.salida/'simulaciones.csv',index=False)
    res.to_csv(a.salida/'resumen_robustez.csv',index=False)
    pd.DataFrame({'mes':list(n),'clientes':list(n.values()),'tasa_baja2':[tasas[m] for m in n]}).to_csv(a.salida/'tasas_2019.csv',index=False)
    print('\nBaseline reproducido en los tres meses. Resultados:',a.salida)


if __name__=='__main__': main()
