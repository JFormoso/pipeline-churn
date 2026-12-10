#!/usr/bin/env python3
"""Tablero acumulativo de churn 2020. Sin entrenamiento al regenerar.
Desde el repo: uv run python dashboard.py
Nuevo mes: caffeinate -i uv run python dashboard.py --mes 202007
Vista previa de un ZIP de resultados: python dashboard.py --zip archivo.zip --salida preview.html
"""
from __future__ import annotations
import argparse, csv, html, io, json, math, os, subprocess, sys, zipfile
from pathlib import Path

MESES = list(range(202001, 202010))
NOMBRES = 'Enero Febrero Marzo Abril Mayo Junio Julio Agosto Septiembre Octubre Noviembre Diciembre'.split()
RAIZ = Path(__file__).resolve().parent
CONFIG = RAIZ / 'config/caminata_hist_3sem_h6.toml'
COLORES = ['#087e83','#687b95','#db9135','#8a64b0','#365b9c']

def mes(m): return NOMBRES[int(m)%100-1] + ' ' + str(int(m)//100)
def esc(x): return html.escape(str(x), quote=True)
def num(x):
    try:
        f=float(x); return f if math.isfinite(f) else None
    except (TypeError,ValueError): return None

def fmt(x,d=0):
    x=num(x)
    return '—' if x is None else f'{x:,.{d}f}'.replace(',','_').replace('.',',').replace('_','.')
def pct(x,d=2): return '—' if num(x) is None else fmt(100*float(x),d)+' %'
def money(x): return '—' if num(x) is None else '$ '+fmt(float(x)/1e6,2)+' M'
def dur(x):
    if num(x) is None: return '—'
    t=round(float(x)); return f'{t//60}:{t%60:02d}'
def total(rows,k):
    vals=[num(r.get(k)) for r in rows]; return sum(vals) if vals and all(v is not None for v in vals) else None

def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

class Fuente:
    def __init__(self, raiz, archivo=None, config=CONFIG):
        self.raiz=Path(raiz); self.z=zipfile.ZipFile(archivo) if archivo else None
        self.config=Path(config)
    def existe(self,p): return p in self.z.namelist() if self.z else (self.raiz/p).is_file()
    def leer(self,p): return self.z.read(p).decode('utf-8-sig') if self.z else (self.raiz/p).read_text(encoding='utf-8-sig')
    def j(self,p): return json.loads(self.leer(p))
    def csv(self,p): return list(csv.DictReader(io.StringIO(self.leer(p))))
    def cerrar(self):
        if self.z: self.z.close()
    def diag(self,m):
        p=f'estado/diagnostico/{m}.parquet'
        if not self.existe(p): return None
        import pandas as pd
        f=io.BytesIO(self.z.read(p)) if self.z else self.raiz/p
        df=pd.read_parquet(f,columns=['variable','p_na','p_cero','nivel','tipo','tratamiento','psi','ref_p_na','ref_p_cero'])
        if df.empty or not df.variable.is_unique or df.variable.isna().any(): raise ValueError(f'Diagnóstico inválido {m}')
        for c in ('p_na','p_cero'):
            if not df[c].between(0,1).all(): raise ValueError(f'{c} inválido {m}')
        if ((df.p_na+df.p_cero)>1+1e-8).any(): raise ValueError(f'NA + cero > 100 % en {m}')
        return df.to_dict('records')


    def top10(self,m):
        """Misma definición y corte temporal que el tablero interno; None = no disponible."""
        j=m-2 if m%100>2 else (m//100-1)*100+10+m%100
        if self.z or not (self.existe(f'estado/tratado/{j}.parquet') and self.existe(f'estado/etiquetas/{j}.parquet')):
            return None
        from churn4.dashboard import top_variables
        from churn4.almacen import Estado
        from churn4.config import cargar as cargar_cfg
        return set(top_variables(Estado(self.raiz/'estado'),cargar_cfg(self.config),m))

def cargar(f):
    logs={m:f.j(f'estado/logs/ciclo_{m}.json') for m in MESES if f.existe(f'estado/logs/ciclo_{m}.json')}
    if not logs: raise ValueError('No hay ciclos de 2020 terminados')
    corte=max(logs)
    if list(logs)!=list(range(202001,corte+1)): raise ValueError('Hay meses intermedios sin ciclo terminado')
    base=f'output/tableros/monitoreo_{corte}.csv'
    if not f.existe(base): raise ValueError(f'Falta {base}. Regenerar el tablero original del último mes.')
    datos={int(r['mes']):r for r in f.csv(base) if 202001<=int(r['mes'])<=corte}
    if set(datos)!=set(logs): raise ValueError('El monitoreo no coincide con los ciclos terminados')
    if len({l['decision']['huella_politica'] for l in logs.values()})!=1: raise ValueError('Cambió la huella de política')
    filas=[]; detalle={}; alertas=[]
    for m,l in logs.items():
        r=datos[m].copy(); d=l['decision']; info=f.j(f'estado/logs/ciclo_datos_{m}.json')
        if int(r['clientes'])!=d['clientes'] or int(r['envios'])!=d['envios']: raise ValueError(f'Monitoreo inconsistente {m}')
        maduro=m<=corte-2 and str(r['maduro']).lower()=='true'
        if m<=corte-2 and not maduro: raise ValueError(f'Falta evaluación madura {m}')
        if not maduro:
            for k in list(r):
                if k.startswith('auc_') or k.startswith('ganancia') or k in ('aciertos','baja2','tasa_baja2','tasa_baja1','envios_max'): r[k]=None
        else:
            for k in ('ganancia','aciertos','baja2','ganancia_max'):
                if num(r.get(k)) is None: raise ValueError(f'Falta {k} de {m}')
            esperado=1100000*float(r['aciertos'])-27500*d['envios']
            if abs(float(r['ganancia'])-esperado)>0.01: raise ValueError(f'Ganancia inconsistente {m}')
        r.update(mes=m,maduro=maduro,clientes=d['clientes'],envios=d['envios'],pct_envios=d['envios']/d['clientes'],
                 activo=l['stacking']['activo'],estrategia='Stacking contemporáneo' if l['stacking']['activo'] else 'Promedio simple',
                 precision=float(r['aciertos'])/d['envios'] if maduro and d['envios'] else None,
                 recall=float(r['aciertos'])/float(r['baja2']) if maduro and float(r['baja2']) else None,
                 ventana=' – '.join(mes(x) for x in (l['ventana']['ventana'][0],l['ventana']['ventana'][-1])),
                 meses_meta=l['stacking']['modos']['contemporaneo']['meses'],
                 ventana_meses=l['ventana']['ventana'], ranking_ref=d['referencias']['ranking_referencia'], ranking=d['scores'], umbral=d['umbral'],
                 referencia_proxy=d.get('referencia_proxy'), ultimo_target=d.get('ultimo_target') or {},
                 segundos=l['segundos']['total'],tiempo_fuente='Registro del ciclo',
                 rotas=info['roturas'].get('confirmada',0),probables=info['roturas'].get('probable',0),drift=info['roturas'].get('drift',0),
                 faltantes=len(info['ingesta'].get('faltantes',[])),no_convertibles=info['no_convertibles'],
                 score_media=num(r.get('prob_media')),alerta_calidad=d.get('alerta_calidad'))
        for k,v in d['envios_referencias'].items(): r['envios_'+k]=v
        for k,v in d['envios_stacking_sombra'].items(): r['envios_stacking_'+k]=v
        if any(x.get('reutilizado') for x in l['modelos'].values()):
            # El tablero se escribe antes del log final. La foto original puede conservar el tiempo anterior.
            anterior=None; p=f'output/tableros/monitoreo_{m}.csv'
            if f.existe(p):
                anterior=next((num(x.get('segundos')) for x in f.csv(p) if int(x['mes'])==m),None)
            r['segundos']=anterior if anterior is not None and anterior>l['segundos']['total'] else None
            r['tiempo_fuente']='Foto de monitoreo previa (reutilización en el último log)' if r['segundos'] else 'Reutilización; duración completa no disponible'
        diag=f.diag(m); detalle[m]={'diag':diag,'rotas':info.get('roturas_confirmadas',[]),'tratamientos':info.get('tratamientos',{}),'top10':f.top10(m) if diag is not None else None}
        r['lift']=r['precision']/float(r['tasa_baja2']) if r['precision'] is not None and num(r.get('tasa_baja2')) and float(r['tasa_baja2'])>0 else None
        r['aprovechada']=float(r['ganancia'])/float(r['ganancia_max']) if maduro and float(r['ganancia_max'])>0 else None
        r['brecha']=float(r['ganancia_max'])-float(r['ganancia']) if maduro else None
        r['n_variables']=sum(info['roturas'].values())
        if diag is not None:
            if len(diag)!=r['n_variables']: raise ValueError(f'Cantidad de variables no coincide {m}')
            if sum(x['nivel']=='confirmada' for x in diag)!=r['rotas']: raise ValueError(f'Roturas no coinciden {m}')
        else: alertas.append(m)
        filas.append(r)
    for r in filas:
        r['alternativas'],r['curva']=evaluar_estrategias(f,r)
    filas[0]['replay']=[f.j(f'estado/logs/replay_{m}.json') for m in range(201908,201913) if f.existe(f'estado/logs/replay_{m}.json')]
    return corte,filas,detalle,alertas

ESTRATEGIAS = [
    ('Contemporáneo adaptativo (principal)','stacking_general_contemporaneo','envios'),
    ('Contemporáneo robusto','stacking_general_contemporaneo_robusto','envios_stacking_contemporaneo_robusto'),
    ('Temporal adaptativo','stacking_general_temporal','envios_stacking_temporal'),
    ('Temporal robusto','stacking_general_robusto','envios_stacking_robusto'),
]

def evaluar_estrategias(f,r):
    """Solo lectura; evalúa scores congelados contra etiquetas disponibles al corte."""
    m=r['mes']; curva=None; out=[]
    principal=r['ranking']
    estrategias=ESTRATEGIAS if r['activo'] else [('Promedio simple (principal)',principal,'envios')]+ESTRATEGIAS[1:]
    etp=f'estado/etiquetas/{m}.parquet'
    et=None
    if r['maduro'] and f.existe(etp):
        import pandas as pd
        et=pd.read_parquet(io.BytesIO(f.z.read(etp)) if f.z else f.raiz/etp,columns=['numero_de_cliente','clase_ternaria'])
        if not et.numero_de_cliente.is_unique: raise ValueError(f'Etiquetas duplicadas {m}')
    for label,mod,k in estrategias:
        n=num(r.get(k)); a=dict(nombre=label,contactos=n,auc=num(r.get('auc_'+mod)),aciertos=None,ganancia=None,precision=None,recall=None)
        if mod==principal:
            a.update(auc=num(r.get('auc_entregado')),aciertos=num(r.get('aciertos')),ganancia=num(r.get('ganancia')),precision=r['precision'],recall=r['recall'])
        p=f'estado/scores/{mod}/{m}.parquet'
        if et is not None and n is not None and f.existe(p):
            import numpy as np
            sc=pd.read_parquet(io.BytesIO(f.z.read(p)) if f.z else f.raiz/p,columns=['numero_de_cliente','score'])
            if not sc.numero_de_cliente.is_unique or len(sc)!=r['clientes'] or not np.isfinite(sc.score).all(): raise ValueError(f'Scores inválidos: {m} {mod}')
            df=sc.merge(et,on='numero_de_cliente',how='left',validate='one_to_one',sort=False)
            if df.clase_ternaria.isna().any(): raise ValueError(f'Etiquetas faltantes: {m} {mod}')
            y=df.clase_ternaria.eq('BAJA+2').to_numpy(); scores=df.score.to_numpy()
            if int(y.sum())!=int(float(r['baja2'])): raise ValueError(f'BAJA+2 inconsistente: {m} {mod}')
            if r['activo'] and int((scores>=r['umbral']).sum())!=int(n): raise ValueError(f'Contactos inconsistentes: {m} {mod}')
            orden=np.argsort(-scores,kind='stable'); hits=np.r_[0,np.cumsum(y[orden],dtype=np.int64)]; ganancias=1100000*hits-27500*np.arange(len(hits)); h=int(hits[int(n)]); g=int(ganancias[int(n)])
            if mod==principal:
                if g!=num(r['ganancia']) or int(ganancias.max())!=num(r['ganancia_max']) or h!=num(r['aciertos']): raise ValueError(f'Curva no coincide con monitoreo {m}')
                opt=int(ganancias.argmax()); limite=min(len(y),max(1,int(len(y)*.15),int(1.15*max(opt,n))))
                # Muestreo visual que conserva extremos de cada bloque, y puntos real/óptimo.
                indices={0,limite,opt,int(n)}
                for bloque in np.array_split(np.arange(limite+1),min(400,limite+1)):
                    indices.update([int(bloque[0]),int(bloque[ganancias[bloque].argmin()]),int(bloque[ganancias[bloque].argmax()])])
                curva=[(i,int(ganancias[i])) for i in sorted(indices)]
            a.update(aciertos=h,ganancia=g,precision=h/n if n else None,recall=h/y.sum() if y.sum() else None)
        out.append(a)
    return out,curva

def curva_svg(r):
    data=r['curva']
    if not data: return '<p class="note">Curva completa no disponible en esta fuente. Se reconstruye localmente a partir de los scores guardados y las etiquetas maduras.</p>'
    W,H,L,R,T,B=650,265,75,20,24,42; xmax=max(x for x,y in data); lo=min(0,min(y for x,y in data)); hi=max(1,max(y for x,y in data)); X=lambda x:L+x/xmax*(W-L-R); Y=lambda y:T+(hi-y)/(hi-lo)*(H-T-B)
    v=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Curva de ganancia acumulada">']
    for i in range(5):
        y=lo+(hi-lo)*i/4;v.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(y)}" y2="{Y(y)}" stroke="#e1e8ed"/><text x="{L-6}" y="{Y(y)+4}" text-anchor="end">{fmt(y/1e6,0)} M</text>')
        x=xmax*i/4;v.append(f'<text x="{X(x)}" y="{H-18}" text-anchor="middle">{fmt(x)}</text>')
    v.append('<polyline fill="none" stroke="#687b95" stroke-width="1.5" points="'+' '.join(f'{X(x):.2f},{Y(y):.2f}' for x,y in data)+'"/>')
    for x,y,c,label in [(r['envios'],num(r['ganancia']),COLORES[0],'Decisión real'),(num(r['envios_max']),num(r['ganancia_max']),COLORES[2],'Óptimo a posteriori')]:
        v.append(f'<line x1="{X(x)}" x2="{X(x)}" y1="{T}" y2="{H-B}" stroke="{c}" stroke-dasharray="4 3"/><circle cx="{X(x)}" cy="{Y(y)}" r="5" fill="{c}"><title>{esc(label)}: {fmt(x)} contactos; {money(y)}</title></circle>')
    v.append(f'<text x="{W/2}" y="{H-3}" text-anchor="middle">Clientes contactados</text></svg>')
    return '<div class="legend"><span><i style="background:#087e83"></i>Decisión real</span><span><i style="background:#db9135"></i>Óptimo a posteriori</span></div>'+''.join(v)+f'<p class="note">Vista hasta {fmt(xmax)} contactos; máximo calculado sobre toda la cartera, incluido cero contactos.</p>'

def ventana_svg(rows):
    meses=list(range(201906,201913))+MESES; W=1080; L=130; step=49; T=64; rh=37; H=T+len(rows)*rh+15
    x=lambda m:L+meses.index(m)*step
    v=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Ventanas de entrenamiento y tiempo por ciclo">']
    v.append(f'<text x="{L+step*3.5}" y="15" text-anchor="middle">2019</text><text x="{L+step*11.5}" y="15" text-anchor="middle">2020</text><text x="1018" y="45" text-anchor="middle">Tiempo</text>')
    for m in meses:
        v.append(f'<text x="{x(m)+step/2}" y="45" text-anchor="middle">{NOMBRES[m%100-1][:3]}</text><line x1="{x(m)}" x2="{x(m)}" y1="52" y2="{H-8}" stroke="#e1e8ed"/>')
    for i,r in enumerate(rows):
        y=T+i*rh;v.append(f'<text x="8" y="{y+17}">{mes(r["mes"])}</text>')
        for m in r['ventana_meses']:v.append(f'<rect x="{x(m)+1}" y="{y}" width="{step-2}" height="24" rx="3" fill="#687b95"><title>{mes(m)} · entrenamiento</title></rect>')
        v.append(f'<rect x="{x(r["mes"])+1}" y="{y}" width="{step-2}" height="24" rx="3" fill="#087e83"><title>{mes(r["mes"])} · predicción</title></rect><text x="1018" y="{y+17}" text-anchor="middle">{dur(r["segundos"])}</text>')
    return '<div class="legend"><span><i style="background:#687b95"></i>Entrenamiento (target maduro)</span><span><i style="background:#087e83"></i>Predicción</span></div><div class="scroll"><div style="min-width:740px">'+''.join(v)+'</svg></div></div>'

def chart(rows, series, format_axis, *, bounds=None, bars=False, zero=False, threshold=None):
    # Gráfico SVG autocontenido. Cada serie: (columna, leyenda, color).
    values=[num(r.get(k)) for r in rows for k,_,_ in series]; values=[v for v in values if v is not None]
    if not values: return '<div class="empty">Sin datos disponibles al corte</div>'
    low,high=bounds or (min([0]+values), max([0]+values)*1.08)
    if high<=low: high=low+1
    W,H,L,R,T,B=620,246,66,18,18,36; pw=W-L-R; ph=H-T-B
    xs=lambda i:L+(i+.5)*pw/len(MESES)
    ys=lambda v:T+(high-v)/(high-low)*ph
    out=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(", ".join(x[1] for x in series))}">']
    for i in range(5):
        v=low+(high-low)*i/4; y=ys(v)
        out.append(f'<line x1="{L}" x2="{W-R}" y1="{y}" y2="{y}" stroke="#e1e8ed"/><text x="{L-8}" y="{y+4}" text-anchor="end">{esc(format_axis(v))}</text>')
    for i,m in enumerate(MESES): out.append(f'<text x="{xs(i)}" y="{H-10}" text-anchor="middle">{NOMBRES[m%100-1][:3]}</text>')
    if threshold is not None and low<=threshold<=high:
        out.append(f'<line x1="{L}" x2="{W-R}" y1="{ys(threshold)}" y2="{ys(threshold)}" stroke="#b7791f" stroke-width="1.7" stroke-dasharray="5 4"/><text x="{W-R-4}" y="{ys(threshold)-6}" text-anchor="end">Umbral 2,5 %</text>')
    if low<0<high: out.append(f'<line x1="{L}" x2="{W-R}" y1="{ys(0)}" y2="{ys(0)}" stroke="#64748b"/>')
    bw=min(19,pw/len(MESES)/(len(series)+.7))
    for j,(k,label,c) in enumerate(series):
        prev=None
        for r in rows:
            v=num(r.get(k)); i=MESES.index(r['mes']); x=xs(i)
            if v is None: prev=None; continue
            y=ys(v); tip=esc(f'{mes(r["mes"])} · {label}: {format_axis(v)}')
            if bars:
                x+=bw*(j-(len(series)-1)/2); base=ys(max(low,min(0,high)))
                out.append(f'<rect x="{x-bw*.43}" y="{min(base,y)}" width="{bw*.86}" height="{max(.8,abs(base-y))}" rx="2" fill="{c}"><title>{tip}</title></rect>')
            else:
                if prev is not None and prev[0]==i-1: out.append(f'<line x1="{prev[1]}" y1="{prev[2]}" x2="{x}" y2="{y}" stroke="{c}" stroke-width="2.5"/>')
                out.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{c}" stroke="white" stroke-width="1"><title>{tip}</title></circle>'); prev=(i,x,y)
    out.append('</svg>')
    legend=''.join(f'<span><i style="background:{c}"></i>{esc(l)}</span>' for _,l,c in series)
    return '<div class="legend">'+legend+'</div>'+''.join(out)

def contactos_svg(rows):
    """Barras en eje izquierdo (clientes), línea en eje derecho (prevalencia)."""
    W,H,L,R,T,B=900,320,77,82,34,44
    pw,ph=W-L-R,H-T-B
    vals=[num(r.get(k)) for r in rows for k in ('envios','aciertos')]
    ymax=max([1]+[v for v in vals if v is not None])
    paso=10**math.floor(math.log10(ymax))/2
    ymax=math.ceil(ymax*1.08/paso)*paso
    tasas=[num(r.get('tasa_baja2')) for r in rows if r['maduro']]
    tasas=[v for v in tasas if v is not None]
    pmax=max(tasas,default=0)
    ppaso=10**math.floor(math.log10(pmax))/2 if pmax>0 else .001
    pmax=max(ppaso,math.ceil(pmax*1.12/ppaso)*ppaso)
    X=lambda i:L+(i+.5)*pw/len(MESES)
    Y=lambda v:T+ph*(1-v/ymax)
    Yp=lambda v:T+ph*(1-v/pmax)
    v=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Clientes contactados y aciertos, eje izquierdo; prevalencia BAJA+2, eje derecho">',
       f'<text x="{L}" y="15" text-anchor="start">Cantidad de clientes</text><text x="{W-R}" y="15" text-anchor="end" style="fill:#a86818">Prevalencia BAJA+2 (%)</text>']
    for i in range(5):
        y=T+ph*(1-i/4)
        v.append(f'<line x1="{L}" x2="{W-R}" y1="{y}" y2="{y}" stroke="#e1e8ed"/><text x="{L-9}" y="{y+4}" text-anchor="end">{fmt(ymax*i/4)}</text><text x="{W-R+9}" y="{y+4}" style="fill:#a86818">{pct(pmax*i/4,2)}</text>')
    for i,m in enumerate(MESES):
        v.append(f'<text x="{X(i)}" y="{H-17}" text-anchor="middle">{NOMBRES[m%100-1][:3]}</text>')
    v.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{H-B}" stroke="#687b95"/><line x1="{W-R}" x2="{W-R}" y1="{T}" y2="{H-B}" stroke="#db9135"/>')
    bw=min(26,pw/len(MESES)*.30)
    for r in rows:
        i=MESES.index(r['mes'])
        for j,(key,label,color) in enumerate([('envios','Contactados',COLORES[0]),('aciertos','Aciertos',COLORES[1])]):
            val=num(r.get(key)) if key=='envios' or r['maduro'] else None
            if val is None: continue
            x=X(i)+(j-.5)*bw
            v.append(f'<rect data-mes="{r["mes"]}" data-serie="{key}" x="{x-bw*.44}" y="{Y(val)}" width="{bw*.88}" height="{max(0,H-B-Y(val))}" rx="2" fill="{color}"><title>{esc(mes(r["mes"]))} · {label}: {fmt(val)}</title></rect>')
    prev=None
    for r in rows:
        i=MESES.index(r['mes']); val=num(r.get('tasa_baja2')) if r['maduro'] else None
        if val is None: prev=None; continue
        x,y=X(i),Yp(val)
        if prev is not None and prev[0]==i-1:
            v.append(f'<line x1="{prev[1]}" y1="{prev[2]}" x2="{x}" y2="{y}" stroke="#db9135" stroke-width="2.5"/>')
        v.append(f'<circle data-mes="{r["mes"]}" data-serie="prevalencia" cx="{x}" cy="{y}" r="5" fill="#db9135" stroke="white" stroke-width="1.5"><title>{esc(mes(r["mes"]))} · Prevalencia: {pct(val,3)}</title></circle>')
        prev=(i,x,y)
    v.append('</svg>')
    return '<div class="legend"><span><i style="background:#087e83"></i>Contactados (izq.)</span><span><i style="background:#687b95"></i>Aciertos (izq.)</span><span><i style="background:#db9135"></i>Prevalencia (der.)</span></div><div class="scroll"><div style="min-width:600px">'+''.join(v)+'</div></div>'

def panel(t,sub,body): return f'<article class="panel"><h3>{esc(t)}</h3><p class="note">{esc(sub)}</p>{body}</article>'
def tiles(items): return '<div class="tiles">'+''.join(f'<div class="tile"><div>{esc(k)}</div><strong>{esc(v)}</strong><small>{esc(s)}</small></div>' for k,v,s in items)+'</div>'
CSS='''*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#182d42;font:15px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1320px;margin:auto;padding:32px 30px 64px}header{background:#132f45;color:white;padding:30px 34px;border-radius:18px}header p{color:#c7dae4;margin:8px 0 0}h1{font-size:clamp(28px,4vw,43px);line-height:1.15;margin:10px 0}h2{font-size:23px;margin:34px 0 12px}h3{font-size:17px;margin:0 0 5px}.eyebrow{font-size:12px;letter-spacing:1.8px;text-transform:uppercase;font-weight:700;color:#85d2d1}.nav{display:flex;flex-wrap:wrap;gap:18px;padding:15px 0 3px}.nav a{color:#235a70;text-decoration:none;font-weight:600}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:18px 0}.tile,.panel{background:white;border:1px solid #dce5eb;border-radius:12px;padding:18px}.tile div{font-size:13px;color:#4f6474}.tile strong{display:block;font-size:27px;letter-spacing:-.8px;color:#123f51;margin:4px 0}.tile small,.note{font-size:12.5px;color:#526879}.note{margin:0 0 10px}.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.full{margin-top:16px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:9px 10px;border-bottom:1px solid #e5ebef;text-align:right;white-space:nowrap}th{background:#eaf0f3;color:#3a566b;font-size:11.5px;letter-spacing:.15px}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f3f8f8}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#465d70}.legend span{display:inline-flex;align-items:center;gap:5px}.legend i{width:10px;height:10px;border-radius:2px}svg{width:100%;display:block;margin-top:6px}svg text{font:11px system-ui;fill:#526879}.empty{padding:65px 10px;text-align:center;color:#687b95;background:#f8fafb;border-radius:8px}.notice{border-left:3px solid #d5983b;padding:8px 14px;background:white;margin:16px 0;color:#56616b;font-size:13px}.timeline{display:grid;grid-template-columns:repeat(9,1fr);gap:6px;margin:18px 0}.step{border:1px solid #d9e4e9;border-radius:8px;padding:9px 5px;text-align:center;background:white;font-size:12px}.step b{display:block}.step.done{border-top:4px solid #087e83}.step.pending{border-top:4px solid #d99c4a}.step.future{border-top:4px solid #c9d4dc;color:#667988}details{border-top:1px solid #e0e8ed;padding:12px 0}summary{cursor:pointer;font-weight:600;color:#285a71}details .scroll{max-height:400px;margin-top:10px}.ultimo-maduro{font-size:19px;margin:18px 0 0}footer{font-size:12px;color:#526879;margin-top:26px}@media(max-width:800px){main{padding:14px}header{padding:22px}.two{grid-template-columns:1fr}.timeline{grid-template-columns:repeat(3,1fr)}}@media print{body{background:white}main{padding:0}header,.step,.tile,.panel{-webkit-print-color-adjust:exact;print-color-adjust:exact}.panel{break-inside:avoid}.nav{display:none}.two{grid-template-columns:1fr 1fr}.scroll{overflow:visible}table{font-size:10px}th,td{padding:4px}.tile strong{font-size:22px}}'''

def render(corte,rows,detalle,alertas):
    maduras=[r for r in rows if r['maduro']]; g=total(maduras,'ganancia')
    timeline=''.join(f'<div class="step {"done" if m<=corte-2 else "pending" if m<=corte else "future"}"><b>{NOMBRES[m%100-1][:3].capitalize()}</b>{"Evaluado" if m<=corte-2 else "Target pendiente" if m<=corte else "Por recibir"}</div>' for m in MESES)
    kpi=tiles([('Meses procesados',f'{len(rows)} / 9',f'{len(maduras)} con target maduro'),('Ganancia acumulada',money(g),'Solo meses evaluados'),('Última entrega',fmt(rows[-1]['envios']),mes(rows[-1]['mes'])+' · '+pct(rows[-1]['pct_envios'])+' de la cartera')])
    if maduras:
        u=max(maduras,key=lambda r:r['mes'])
        kpi+='<h2 class="ultimo-maduro">Último mes con target maduro · '+esc(mes(u['mes']))+'</h2>'+tiles([('Ganancia',money(u['ganancia']),'Realizada'),('AUC',fmt(u.get('auc_entregado'),5),'Ranking entregado'),('Recall',pct(u['recall']),'Aciertos / BAJA+2 reales'),('Precisión',pct(u['precision']),'Aciertos / contactados')])
    else:
        kpi+='<h2 class="ultimo-maduro">Último mes con target maduro</h2><p class="note">Aún no hay resultados evaluables.</p>' 
    notice=('<div class="notice">No se encontraron los Parquet de diagnóstico de '+esc(', '.join(mes(m) for m in alertas))+'. El detalle por variable de esos meses no está disponible.</div>') if alertas else ''
    eco=table(['Mes','Estado','Clientes','Contactos','% contactos','BAJA+2','Aciertos','Precisión','Recall','Ganancia','Óptima a posteriori','Lift'],[[mes(r['mes']), 'Evaluado' if r['maduro'] else 'Pendiente',fmt(r['clientes']),fmt(r['envios']),pct(r['pct_envios']),fmt(r.get('baja2')),fmt(r.get('aciertos')),pct(r['precision']),pct(r['recall']),money(r.get('ganancia')),money(r.get('ganancia_max')),fmt(r['lift'],1)+'×' if r['lift'] is not None else '—'] for r in rows])
    calidad=table(['Mes','Variables','Roturas','Probables','Drift','PSI máx.','PSI score','Col. faltantes','No convertibles'],[[mes(r['mes']),fmt(r['n_variables']),fmt(r['rotas']),fmt(r['probables']),fmt(r['drift']),fmt(r.get('psi_var_max'),3),fmt(r.get('psi_score'),3),fmt(r['faltantes']),fmt(r['no_convertibles'])] for r in rows])
    diagdetails=''
    for r in rows:
        m=r['mes']; d=detalle[m]; ds=d['diag']; body=''
        if d['rotas']: body+='<p><b>Confirmadas:</b> '+esc(', '.join(f'{v} ({d["tratamientos"].get(v,"—")})' for v in d['rotas']))+'</p>'
        else: body+='<p>Sin roturas confirmadas.</p>'
        if ds is not None:
            ds=sorted(ds,key=lambda x:({'confirmada':0,'probable':1,'drift':2,'ok':3}.get(x['nivel'],4),str(x['variable'])))
            top=d.get('top10')
            body+=table(['Variable','Top 10','Nivel','Tipo','Tratamiento','NA % actual','NA % histórico','0 % actual','0 % histórico','PSI'],[[x['variable'],('Sí' if x['variable'] in top else 'No') if top is not None else '—',x['nivel'],x['tipo'],x['tratamiento'],pct(x['p_na']),pct(x['ref_p_na']),pct(x['p_cero']),pct(x['ref_p_cero']),fmt(x['psi'],3)] for x in ds])
        else: body+='<p class="note">Diagnóstico por variable no disponible en esta fuente.</p>'
        diagdetails+=f'<details><summary>{esc(mes(m))} · {r["rotas"]} confirmadas</summary>{body}</details>'
    alternativas=''.join(f'<details {"open" if r["mes"]==corte else ""}><summary>{mes(r["mes"])} · {"evaluado" if r["maduro"] else "target pendiente"}</summary>'+table(['Estrategia','Contactos','Aciertos','Precisión','Recall','Ganancia','AUC'],[[a['nombre'],fmt(a['contactos']),fmt(a['aciertos']),pct(a['precision']),pct(a['recall']),money(a['ganancia']),fmt(a['auc'],5)] for a in r['alternativas']])+'</details>' for r in rows)
    curvas=''.join(f'<details><summary>{mes(r["mes"])} · {money(r["ganancia"])} / {money(r["ganancia_max"])}</summary>'+table(['Decisión','Contactos','Ganancia'],[['Real',fmt(r['envios']),money(r['ganancia'])],['Óptimo a posteriori',fmt(r['envios_max']),money(r['ganancia_max'])]])+curva_svg(r)+'</details>' for r in maduras)
    s=lambda k,l,i:(k,l,COLORES[i]); M=lambda v:fmt(v/1e6,0)+' M'; P=lambda v:pct(v,1)
    def group(panels): return '<div class="two">'+''.join(panels)+'</div>'
    content=header=f'<header><div class="eyebrow">Evaluación temporal · Churn bancario</div><h1>Caminata 2020</h1><p>Estado al cierre de {esc(mes(corte))} · v3 + v4 + v5 · tres semillas por modelo · seis hilos</p><p>Predicción BAJA+2: el resultado real se conoce dos meses después.</p></header>'
    content+='<nav class="nav"><a href="#economia">Resultados</a><a href="#calidad">Calidad de datos</a><a href="#politica">Estrategias</a><a href="#tiempos">Tiempos</a></nav><div class="timeline">'+timeline+'</div>'+kpi+notice
    content+='<h2 id="economia">01 · Resultados predictivos y económicos</h2>'+'<div class="full">'+panel('Contactados, aciertos y prevalencia','Barras: cantidades (eje izquierdo). Línea: prevalencia real de BAJA+2 (eje derecho). Los aciertos y la prevalencia solo aparecen con target maduro.',contactos_svg(rows))+'</div><div class="full">'+group([
      panel('Ganancia mensual','Ganancia realizada y óptimo a posteriori del ranking entregado. Millones de pesos.',chart(rows,[s('ganancia','Realizada',0),s('ganancia_max','Ganancia óptima a posteriori',1)],M,bars=True)),
      panel('AUC contra BAJA+2','Solo se muestran meses con etiquetas maduras.',chart(rows,[s('auc_entregado','Ranking entregado',0),s('auc_v3','v3',1),s('auc_v4','v4',2),s('auc_v5','v5',3),s('auc_promedio_general','Promedio v3+v4+v5',4)],lambda v:fmt(v,3),bounds=(min(.85,min([num(r[k]) for r in maduras for k in ('auc_entregado','auc_v3','auc_v4','auc_v5','auc_promedio_general') if num(r.get(k)) is not None],default=.85)),1))),
      panel('Precisión y rentabilidad','Aciertos entre contactos. Por encima del 2,5 % la ganancia realizada es positiva.',chart(rows,[s('precision','Precisión',0)],P,threshold=.025,bounds=(0,max(.03,max([r['precision'] or 0 for r in rows])*1.12)))),
      panel('Lift de la selección','Precisión / prevalencia. Cuántas veces supera una selección al azar.',chart(rows,[s('lift','Lift',0)],lambda v:fmt(v,1)+'×'))])+ '</div><div class="panel full"><p class="note">La ganancia óptima a posteriori es el mejor corte del mismo ranking conociendo las etiquetas reales; no se usa para decidir el mes actual.</p>'+eco+'</div><div class="panel full"><h3>Curvas de ganancia por mes</h3>'+curvas+'</div>'
    content+='<h2 id="calidad">02 · Calidad y estabilidad de los datos</h2>'+group([
      panel('Variables señaladas','Confirmadas: tratamiento aplicado. Probables y drift: monitoreo.',chart(rows,[s('rotas','Confirmadas',2),s('probables','Probables',1),s('drift','Drift',0)],lambda v:fmt(v),bars=True)),
      panel('PSI de variables','Máximo entre variables no confirmadas como rotas y máximo entre las 10 con mayor señal predictiva univariada (|AUC − 0,5| en el último mes maduro; puede incluir rotas). PSI contra el mes anterior.',chart(rows,[s('psi_var_max','PSI máximo',2),s('psi_top10_max','PSI máximo top-10',1)],lambda v:fmt(v,2))),
      panel('PSI del score','Solo comparable cuando se mantiene el mismo tipo de score entre meses.',chart(rows,[s('psi_score','PSI score entregado',0)],lambda v:fmt(v,3)))])+ '<div class="panel full">'+calidad+'</div><div class="panel full"><h3>Diagnóstico por variable</h3><p class="note">Expandir cada mes para ver NA y ceros por variable antes del tratamiento. Las referencias históricas son las medianas de meses previos sin rotura confirmada de esa variable, según el detector. Top 10: variables con mayor |AUC − 0,5| univariado en el último mes maduro disponible al procesar cada mes (m−2); no equivale a importancia de LightGBM. Los guiones indican datos no disponibles. Un cero o NA no constituye por sí mismo un error. Las roturas son alertas del detector, no confirmación externa de errores.</p>'+diagdetails+'</div>'
    content+='<h2 id="politica">03 · Comparación de estrategias de selección de clientes</h2><div class="panel"><p class="note">Solo la estrategia principal determina la entrega. Las demás se evalúan con sus propios scores y el mismo umbral económico. Los guiones indican resultados pendientes o no disponibles en la fuente. En el estado local se calculan con los scores y etiquetas guardados.</p>'+alternativas+'</div>'
    content+='<h2 id="tiempos">04 · Ejecución mensual del pipeline</h2><div class="panel"><h3>Ventana de entrenamiento y duración del ciclo</h3><p class="note">Seis meses maduros por modelo base. El mes intermedio no entra al entrenamiento porque su target BAJA+2 todavía no está completo.</p>'+ventana_svg(rows)+'</div>'
    recuperados=[r for r in rows if r['tiempo_fuente']!='Registro del ciclo']
    if recuperados: content+='<p class="note">Duraciones recuperadas o no disponibles por reutilización: '+esc(', '.join(mes(r['mes'])+': '+r['tiempo_fuente'] for r in recuperados))+'.</p>'
    content+='<footer>Ganancia: +1.072.500 por acierto y −27.500 por falso positivo. No se imputan ganancias pendientes como cero. NA y cero se calculan antes de tratar roturas; cero no es necesariamente un error. Fuente: monitoreo acumulado, registros mensuales, diagnóstico por variable y, cuando están disponibles, scores congelados y etiquetas maduras. El tablero no cambia predicciones, etiquetas ni decisiones.</footer>'
    return '<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Caminata 2020 · Churn</title><style>'+CSS+'</style></head><body><main>'+content+'</main></body></html>'

def escribir(raiz, salida, archivo=None, config=CONFIG):
    f=Fuente(raiz,archivo,config)
    try: corte,rows,detalle,alertas=cargar(f); pagina=render(corte,rows,detalle,alertas)
    finally: f.cerrar()
    salida=Path(salida); salida.parent.mkdir(parents=True,exist_ok=True)
    tmp=salida.with_suffix('.html.tmp'); tmp.write_text(pagina,encoding='utf-8'); os.replace(tmp,salida)
    print(f'Tablero actualizado hasta {corte}: {salida.resolve()}')
    if alertas: print('AVISO: faltan diagnósticos de NA/ceros para',alertas)
    faltan=[r['mes'] for r in rows if r['maduro'] and (r['curva'] is None or any(a['contactos'] is not None and a['ganancia'] is None for a in r['alternativas']))]
    if faltan: print('AVISO: curvas o ganancias alternativas no disponibles para',faltan)

def ejecutar(raiz,config,m,datos):
    import tomllib
    raiz=Path(raiz).resolve(); config=Path(config).resolve()
    if not (raiz/'estado/integracion_config.json').is_file(): raise ValueError('No se encontró el manifiesto de la caminata integrada')
    cfg=tomllib.loads(config.read_text()); man=json.loads((raiz/'estado/integracion_config.json').read_text())['config']
    if not cfg['integracion'].get('replay_historico') or cfg['stacking_general']['desde_produccion']!=201908 or cfg['produccion']['semillas']!=3 or cfg['integracion']['hilos']!=6 or cfg['integracion']['stacking_principal']!='contemporaneo' or cfg['stacking_general']['modelos']!=['v3','v4','v5']:
        raise ValueError('Configuración distinta de la caminata acordada')
    # Validación completa de la configuración congelada antes de incorporar el CSV.
    from churn4.config import cargar as cargar_cfg
    from churn4.almacen import Estado
    from churn4.integracion import verificar_config
    verificar_config(Estado(raiz/'estado'),cargar_cfg(config))
    logs=[x for x in MESES if (raiz/f'estado/logs/ciclo_{x}.json').is_file()]
    if logs!=list(range(202001,m)): raise ValueError(f'Se esperaba una secuencia completa hasta {m-1}; ciclos existentes: {logs}. No se reejecutan ciclos terminados.')
    origen=(Path(datos)/f'{m}.csv').resolve(strict=True); dest=raiz/f'input/{m}.csv'
    if not origen.is_file(): raise ValueError('La entrada debe ser un CSV regular')
    futuros=[p.name for p in (raiz/'input').glob('*.csv') if p.stem.isdigit() and int(p.stem)>m]
    if futuros: raise ValueError(f'Hay archivos futuros en input: {futuros}')
    if dest.exists() or dest.is_symlink():
        if not dest.is_file() or not dest.samefile(origen): raise ValueError(f'Entrada existente distinta: {dest}')
    else: dest.symlink_to(origen)
    cmd=[sys.executable,'-m','churn4.cli','--config',str(config),'--raiz',str(raiz),'mes','--mes',str(m),'--hilos','6']
    subprocess.run(cmd,check=True)
    if not (raiz/f'estado/logs/ciclo_{m}.json').is_file(): raise RuntimeError('No se guardó el ciclo mensual')
    if not (raiz/f'output/tableros/monitoreo_{m}.csv').is_file():
        subprocess.run([sys.executable,'-m','churn4.cli','--config',str(config),'--raiz',str(raiz),'dashboard','--mes',str(m)],check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--raiz',default=RAIZ); p.add_argument('--config',default=CONFIG); p.add_argument('--datos',default=RAIZ / 'input'); p.add_argument('--mes',type=int,choices=[202007,202008,202009]); p.add_argument('--salida'); p.add_argument('--zip'); a=p.parse_args()
    if a.zip and a.mes: p.error('--zip es solo para vista previa')
    if a.mes: ejecutar(a.raiz,a.config,a.mes,a.datos)
    escribir(a.raiz,a.salida or ('dashboard_caminata_nueva_preview.html' if a.zip else str(Path(a.raiz)/'output/dashboard_caminata.html')),a.zip,a.config)

if __name__=='__main__': main()
