#!/usr/bin/env python3
"""Tablero acumulativo de churn 2020. Sin entrenamiento al regenerar.
Desde el repo: uv run python dashboard_caminata.py
Nuevo mes: caffeinate -i uv run python dashboard_caminata.py --mes 202007
Vista previa de un ZIP de resultados: python dashboard_caminata.py --zip archivo.zip --salida preview.html
"""
from __future__ import annotations
import argparse, csv, html, io, json, math, os, subprocess, sys, zipfile
from pathlib import Path

MESES = list(range(202001, 202010))
NOMBRES = 'Enero Febrero Marzo Abril Mayo Junio Julio Agosto Septiembre Octubre Noviembre Diciembre'.split()
RAIZ = '../experimentos/08_caminata_3sem_h6'
CONFIG = 'config/caminata_3sem_h6.toml'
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
    def __init__(self, raiz, archivo=None):
        self.raiz=Path(raiz); self.z=zipfile.ZipFile(archivo) if archivo else None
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
        df=pd.read_parquet(f,columns=['variable','p_na','p_cero','nivel','tipo','tratamiento','psi'])
        if df.empty or not df.variable.is_unique or df.variable.isna().any(): raise ValueError(f'Diagnóstico inválido {m}')
        for c in ('p_na','p_cero'):
            if not df[c].between(0,1).all(): raise ValueError(f'{c} inválido {m}')
        if ((df.p_na+df.p_cero)>1+1e-8).any(): raise ValueError(f'NA + cero > 100 % en {m}')
        return df.to_dict('records')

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
        diag=f.diag(m); detalle[m]={'diag':diag,'rotas':info.get('roturas_confirmadas',[]),'tratamientos':info.get('tratamientos',{})}
        r['na']=r['cero']=None; r['n_variables']=sum(info['roturas'].values())
        if diag is not None:
            if len(diag)!=r['n_variables']: raise ValueError(f'Cantidad de variables no coincide {m}')
            r['na']=sum(x['p_na'] for x in diag)/len(diag); r['cero']=sum(x['p_cero'] for x in diag)/len(diag)
            if sum(x['nivel']=='confirmada' for x in diag)!=r['rotas']: raise ValueError(f'Roturas no coinciden {m}')
        else: alertas.append(m)
        filas.append(r)
    return corte,filas,detalle,alertas

def chart(rows, series, format_axis, *, bounds=None, bars=False, zero=False):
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

def panel(t,sub,body): return f'<article class="panel"><h3>{esc(t)}</h3><p class="note">{esc(sub)}</p>{body}</article>'
def tiles(items): return '<div class="tiles">'+''.join(f'<div class="tile"><div>{esc(k)}</div><strong>{esc(v)}</strong><small>{esc(s)}</small></div>' for k,v,s in items)+'</div>'
CSS='''*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#182d42;font:15px/1.5 system-ui,-apple-system,sans-serif}main{max-width:1320px;margin:auto;padding:32px 30px 64px}header{background:#132f45;color:white;padding:30px 34px;border-radius:18px}header p{color:#c7dae4;margin:8px 0 0}h1{font-size:clamp(28px,4vw,43px);line-height:1.15;margin:10px 0}h2{font-size:23px;margin:34px 0 12px}h3{font-size:17px;margin:0 0 5px}.eyebrow{font-size:12px;letter-spacing:1.8px;text-transform:uppercase;font-weight:700;color:#85d2d1}.nav{display:flex;flex-wrap:wrap;gap:18px;padding:15px 0 3px}.nav a{color:#235a70;text-decoration:none;font-weight:600}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:18px 0}.tile,.panel{background:white;border:1px solid #dce5eb;border-radius:12px;padding:18px}.tile div{font-size:13px;color:#4f6474}.tile strong{display:block;font-size:27px;letter-spacing:-.8px;color:#123f51;margin:4px 0}.tile small,.note{font-size:12.5px;color:#526879}.note{margin:0 0 10px}.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.full{margin-top:16px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:9px 10px;border-bottom:1px solid #e5ebef;text-align:right;white-space:nowrap}th{background:#eaf0f3;color:#3a566b;font-size:11.5px;letter-spacing:.15px}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f3f8f8}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#465d70}.legend span{display:inline-flex;align-items:center;gap:5px}.legend i{width:10px;height:10px;border-radius:2px}svg{width:100%;display:block;margin-top:6px}svg text{font:11px system-ui;fill:#526879}.empty{padding:65px 10px;text-align:center;color:#687b95;background:#f8fafb;border-radius:8px}.notice{border-left:3px solid #d5983b;padding:8px 14px;background:white;margin:16px 0;color:#56616b;font-size:13px}.timeline{display:grid;grid-template-columns:repeat(9,1fr);gap:6px;margin:18px 0}.step{border:1px solid #d9e4e9;border-radius:8px;padding:9px 5px;text-align:center;background:white;font-size:12px}.step b{display:block}.step.done{border-top:4px solid #087e83}.step.pending{border-top:4px solid #d99c4a}.step.future{border-top:4px solid #c9d4dc;color:#667988}details{border-top:1px solid #e0e8ed;padding:12px 0}summary{cursor:pointer;font-weight:600;color:#285a71}details .scroll{max-height:400px;margin-top:10px}footer{font-size:12px;color:#526879;margin-top:26px}@media(max-width:800px){main{padding:14px}header{padding:22px}.two{grid-template-columns:1fr}.timeline{grid-template-columns:repeat(3,1fr)}}@media print{body{background:white}main{padding:0}header,.step,.tile,.panel{-webkit-print-color-adjust:exact;print-color-adjust:exact}.panel{break-inside:avoid}.nav{display:none}.two{grid-template-columns:1fr 1fr}.scroll{overflow:visible}table{font-size:10px}th,td{padding:4px}.tile strong{font-size:22px}}'''

def render(corte,rows,detalle,alertas):
    maduras=[r for r in rows if r['maduro']]; g=total(maduras,'ganancia'); mx=total(maduras,'ganancia_max'); hits=total(maduras,'aciertos'); bajas=total(maduras,'baja2'); c=total(maduras,'envios')
    timeline=''.join(f'<div class="step {"done" if m<=corte-2 else "pending" if m<=corte else "future"}"><b>{NOMBRES[m%100-1][:3].capitalize()}</b>{"Evaluado" if m<=corte-2 else "Target pendiente" if m<=corte else "Por recibir"}</div>' for m in MESES)
    kpi=tiles([('Meses procesados',f'{len(rows)} / 9',f'{len(maduras)} con target maduro'),('Ganancia acumulada',money(g),'Solo meses evaluados'),('Máximo retrospectivo',money(mx),'Mismo ranking; no operativo'),('Aciertos / bajas',f'{fmt(hits)} / {fmt(bajas)}',f'Recall: {pct(hits/bajas) if bajas else "—"}'),('Contactos acumulados',fmt(total(rows,'envios')),'Incluye targets pendientes'),('Última entrega',fmt(rows[-1]['envios']),pct(rows[-1]['pct_envios'])+' de la cartera')])
    notice=('<div class="notice">Vista previa: el ZIP no incluye los Parquet de diagnóstico de '+esc(', '.join(mes(m) for m in alertas))+'. Los porcentajes de NA y ceros figuran como no disponibles. Al generar en el estado local se completarán con las mediciones reales.</div>') if alertas else ''
    eco=table(['Mes','Estado','Clientes','Contactos','% contactos','BAJA+2','Aciertos','Precisión','Recall','Ganancia','Máx. retro.'],[[mes(r['mes']), 'Evaluado' if r['maduro'] else 'Pendiente',fmt(r['clientes']),fmt(r['envios']),pct(r['pct_envios']),fmt(r.get('baja2')),fmt(r.get('aciertos')),pct(r['precision']),pct(r['recall']),money(r.get('ganancia')),money(r.get('ganancia_max'))] for r in rows])
    calidad=table(['Mes','Variables','NA %','0 %','Roturas','Probables','Drift','PSI máx.','PSI score','Col. faltantes','No convertibles'],[[mes(r['mes']),fmt(r['n_variables']),pct(r['na']),pct(r['cero']),fmt(r['rotas']),fmt(r['probables']),fmt(r['drift']),fmt(r.get('psi_var_max'),3),fmt(r.get('psi_score'),3),fmt(r['faltantes']),fmt(r['no_convertibles'])] for r in rows])
    diagdetails=''
    for r in rows:
        m=r['mes']; d=detalle[m]; ds=d['diag']; body=''
        if d['rotas']: body+='<p><b>Confirmadas:</b> '+esc(', '.join(f'{v} ({d["tratamientos"].get(v,"—")})' for v in d['rotas']))+'</p>'
        else: body+='<p>Sin roturas confirmadas.</p>'
        if ds is not None:
            ds=sorted(ds,key=lambda x:({'confirmada':0,'probable':1,'drift':2,'ok':3}.get(x['nivel'],4),str(x['variable'])))
            body+=table(['Variable','Nivel','Tipo','Tratamiento','NA %','0 %','PSI'],[[x['variable'],x['nivel'],x['tipo'],x['tratamiento'],pct(x['p_na']),pct(x['p_cero']),fmt(x['psi'],3)] for x in ds])
        else: body+='<p class="note">Detalle de NA y ceros no incluido en el ZIP.</p>'
        diagdetails+=f'<details><summary>{esc(mes(m))} · {r["rotas"]} confirmadas</summary>{body}</details>'
    pol=table(['Mes','Estrategia','Contactos','Adaptativa','Robusta','Intermedia','Cont. robusto','Temporal','Temp. robusto','Meses meta','Referencia proxy'],[[mes(r['mes']),r['estrategia'],fmt(r['envios']),fmt(r.get('envios_adaptativa')),fmt(r.get('envios_robusta')),fmt(r.get('envios_intermedia')),fmt(r.get('envios_stacking_contemporaneo_robusto')),fmt(r.get('envios_stacking_temporal')),fmt(r.get('envios_stacking_robusto')),', '.join(str(x) for x in r['meses_meta']) or '—','Sí' if r['referencia_proxy'] else 'No'] for r in rows])
    det_target=table(['Decisión en','Target conocido','BAJA+2','Tasa','Mediana previa','Ratio','Nivel','Peso robusto'],[[mes(r['mes']),mes(r['ultimo_target']['mes']),fmt(r['ultimo_target']['baja2']),pct(r['ultimo_target']['tasa'],3),pct(r['ultimo_target'].get('referencia'),3),fmt(r['ultimo_target'].get('ratio'),3),r['ultimo_target']['nivel'],fmt(r['ultimo_target']['peso_robusto'],2)] for r in rows])
    t=table(['Mes','Ciclo (min:s)','Origen del tiempo','Ventana de entrenamiento'],[[mes(r['mes']),dur(r['segundos']),r['tiempo_fuente'],r['ventana']] for r in rows])
    s=lambda k,l,i:(k,l,COLORES[i]); M=lambda v:fmt(v/1e6,0)+' M'; P=lambda v:pct(v,1)
    def group(panels): return '<div class="two">'+''.join(panels)+'</div>'
    content=header=f'<header><div class="eyebrow">Evaluación temporal · Churn bancario</div><h1>Caminata 2020</h1><p>Estado al cierre de {esc(mes(corte))} · v3 + v4 + v5 · tres semillas por modelo · seis hilos</p><p>Predicción BAJA+2: el resultado real se conoce dos meses después.</p></header>'
    content+='<nav class="nav"><a href="#economia">Resultados</a><a href="#calidad">Calidad de datos</a><a href="#politica">Decisiones y anomalías</a><a href="#tiempos">Tiempos</a></nav>'+timeline+kpi+notice
    content+='<h2 id="economia">01 · Resultados predictivos y económicos</h2>'+group([
      panel('Ganancia mensual','Ganancia realizada y máximo retrospectivo del ranking entregado. Millones de pesos.',chart(rows,[s('ganancia','Realizada',0),s('ganancia_max','Máximo retrospectivo',1)],M,bars=True)),
      panel('Contactos','Porcentaje de clientes seleccionados sobre la cartera del mes.',chart(rows,[s('pct_envios','Proporción contactada',0)],P,bars=True)),
      panel('AUC contra BAJA+2','Solo se muestran meses con etiquetas maduras.',chart(rows,[s('auc_entregado','Ranking entregado',0),s('auc_v3','v3',1),s('auc_v4','v4',2),s('auc_v5','v5',3),s('auc_promedio_general','Promedio v3+v4+v5',4)],lambda v:fmt(v,3),bounds=(min(.85,min([num(r[k]) for r in maduras for k in ('auc_entregado','auc_v3','auc_v4','auc_v5','auc_promedio_general') if num(r.get(k)) is not None],default=.85)),1))),
      panel('Prevalencia y precisión','Tasa de BAJA+2 observada y proporción de aciertos entre contactos.',chart(rows,[s('tasa_baja2','Prevalencia BAJA+2',1),s('precision','Precisión',0)],P))])+ '<div class="panel full">'+eco+'</div>'
    content+='<h2 id="calidad">02 · Calidad y estabilidad de los datos</h2>'+group([
      panel('NA y ceros antes del tratamiento','Promedio de las proporciones por variable, excluyendo ID y mes; denominador: todos los clientes. Datos crudos ya normalizados por ingesta.',chart(rows,[s('na','NA',0),s('cero','Ceros',2)],P,bounds=(0,1))),
      panel('Variables señaladas','Confirmadas: tratamiento aplicado. Probables y drift: monitoreo.',chart(rows,[s('rotas','Confirmadas',2),s('probables','Probables',1),s('drift','Drift',0)],lambda v:fmt(v),bars=True)),
      panel('PSI de variables','Máximo entre variables no confirmadas como rotas, contra el mes anterior. No se recorta la escala.',chart(rows,[s('psi_var_max','PSI máximo',2),s('psi_top10_max','PSI máximo top-10',1)],lambda v:fmt(v,2))),
      panel('PSI del score','Solo comparable cuando se mantiene el mismo tipo de score entre meses.',chart(rows,[s('psi_score','PSI score entregado',0)],lambda v:fmt(v,3)))])+ '<div class="panel full">'+calidad+'</div><div class="panel full"><h3>Diagnóstico por variable</h3><p class="note">Expandir cada mes para ver NA %, 0 %, nivel y tratamiento. Las roturas son alertas del detector, no confirmación externa de errores.</p>'+diagdetails+'</div>'
    content+='<h2 id="politica">03 · Política de contactos y anomalías</h2>'+group([
      panel('Envíos y referencias','Las referencias y variantes en sombra no generan contactos adicionales.',chart(rows,[s('envios','Efectivos',0),s('envios_adaptativa','Ref. adaptativa',1),s('envios_robusta','Ref. robusta',2),s('envios_stacking_contemporaneo_robusto','Contemporáneo robusto',3)],lambda v:fmt(v))),
      panel('Prevalencia conocida al decidir','Cada punto muestra el target que acaba de madurar (mes de decisión −2).',chart([dict(r, tasa=r['ultimo_target']['tasa'],med=r['ultimo_target'].get('referencia'),lim=(r['ultimo_target']['referencia']*.5 if r['ultimo_target'].get('referencia') is not None else None)) for r in rows],[s('tasa','Tasa observada',0),s('med','Mediana previa',1),s('lim','Límite inferior',2)],lambda v:pct(v,2)))])+ '<div class="panel full"><h3>Decisiones y estrategias en sombra</h3>'+pol+'</div><div class="panel full"><h3>Diagnóstico de prevalencia al tomar cada decisión</h3>'+det_target+'</div>'
    content+='<h2 id="tiempos">04 · Presupuesto computacional</h2><div class="panel"><h3>Duración del ciclo mensual</h3><p class="note">Objetivo: 14:30–15:30. Los tiempos de reutilización no se cuentan como entrenamiento completo.</p>'+chart([dict(r,objetivo=900) for r in rows],[s('segundos','Tiempo de ciclo',0),s('objetivo','Objetivo de 15 minutos',2)],dur)+t+'</div>'
    content+='<footer><b>Metodología:</b> ventana móvil de seis meses maduros, promedio simple hasta disponer de tres meses de scores maduros del nuevo ensamble; después, stacking contemporáneo adaptativo y umbral de 2,5 %. Ganancia: +1.072.500 por acierto y −27.500 por falso positivo. No se imputan ganancias pendientes como cero. NA y cero se calculan antes de tratar roturas; cero no es necesariamente un error. Fuente: monitoreo acumulado del último ciclo, registros mensuales y diagnóstico por variable. El tablero no cambia predicciones, etiquetas ni decisiones.</footer>'
    return '<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Caminata 2020 · Churn</title><style>'+CSS+'</style></head><body><main>'+content+'</main></body></html>'

def escribir(raiz, salida, archivo=None):
    f=Fuente(raiz,archivo)
    try: corte,rows,detalle,alertas=cargar(f); pagina=render(corte,rows,detalle,alertas)
    finally: f.cerrar()
    salida=Path(salida); salida.parent.mkdir(parents=True,exist_ok=True)
    tmp=salida.with_suffix('.html.tmp'); tmp.write_text(pagina,encoding='utf-8'); os.replace(tmp,salida)
    print(f'Tablero actualizado hasta {corte}: {salida.resolve()}')
    if alertas: print('AVISO: faltan diagnósticos de NA/ceros para',alertas)

def ejecutar(raiz,config,m,datos):
    import tomllib
    raiz=Path(raiz).resolve(); config=Path(config).resolve()
    if not (raiz/'estado/integracion_config.json').is_file(): raise ValueError('No se encontró el manifiesto de la caminata integrada')
    cfg=tomllib.loads(config.read_text()); man=json.loads((raiz/'estado/integracion_config.json').read_text())['config']
    if cfg['produccion']['semillas']!=3 or cfg['integracion']['hilos']!=6 or cfg['integracion']['stacking_principal']!='contemporaneo' or cfg['stacking_general']['modelos']!=['v3','v4','v5']:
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
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--raiz',default=RAIZ); p.add_argument('--config',default=CONFIG); p.add_argument('--datos',default='../datos_originales'); p.add_argument('--mes',type=int,choices=[202007,202008,202009]); p.add_argument('--salida'); p.add_argument('--zip'); a=p.parse_args()
    if a.zip and a.mes: p.error('--zip es solo para vista previa')
    if a.mes: ejecutar(a.raiz,a.config,a.mes,a.datos)
    escribir(a.raiz,a.salida or ('dashboard_caminata_preview.html' if a.zip else str(Path(a.raiz)/'output/dashboard_caminata.html')),a.zip)

if __name__=='__main__': main()
