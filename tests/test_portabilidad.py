import json
from pathlib import Path
import shutil
from churn4 import modelos_extendidos as M, produccion as P, integracion as I
from churn4.config import cargar
from churn4.almacen import Estado
from test_modelos_extendidos import datos  # noqa: F401

ROOT=Path(__file__).resolve().parents[1]

def test_identidad_estable_al_copiar(datos,tmp_path):
    cfg,f,d=datos
    r=M.modelo_base(f,f,cfg,'v5',202001,2)
    assert not r['reutilizado']
    antigua=str(f.raiz.resolve()); nueva=tmp_path/'movido'
    shutil.copytree(f.raiz,nueva)
    (nueva/'.identidad_fuente.json').write_text(json.dumps({'identidad':antigua}))
    e=Estado(nueva)
    assert M.identidad_fuente(e)==antigua
    assert M.modelo_base(e,e,cfg,'v5',202001,2)['reutilizado']
    assert P._ruta_meta(e,'v5',202001).read_bytes()==P._ruta_meta(f,'v5',202001).read_bytes()

def test_config_autonoma(tmp_path):
    cfg=cargar(ROOT/'config/caminata_hist_3sem_h6.toml')
    e=Estado(tmp_path/'estado')
    shutil.copytree(ROOT/'config/hpo',e.raiz/'hpo')
    I.verificar_config(e,cfg)
    assert P.elegido(e,'v3',202001)['arboles']==378
    assert P.elegido(e,'v4',202001)['arboles']==341
    assert cfg['integracion']['replay_historico'] and cfg['produccion']['semillas']==3

def test_migracion_sin_enlaces_y_sin_modificar_original(tmp_path,monkeypatch):
    import importlib.util
    from churn4 import calendario as cal, longitudinal as L
    from churn4.config import huella
    spec=importlib.util.spec_from_file_location('migrar_estado',ROOT/'scripts/migrar_estado.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    origen=tmp_path/'origen'; destino=tmp_path/'nuevo'; datos=tmp_path/'datos'
    for n in ('input','output','estado'):
        (destino/n).mkdir(parents=True,exist_ok=True); (destino/n/'.gitkeep').touch()
        (origen/n).mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'config',destino/'config')
    monkeypatch.setattr(mod,'ROOT',destino); monkeypatch.setattr(mod,'CFG',destino/'config/caminata_hist_3sem_h6.toml')
    e=Estado(origen/'estado'); cfg=cargar(mod.CFG); shutil.copytree(destino/'config/hpo',e.raiz/'hpo')
    I.verificar_config(e,cfg)
    datos.mkdir()
    for m in cal.rango(201901,202006):
        p=datos/f'{m}.csv'; p.write_text(f'numero_de_cliente,foto_mes\n1,{m}\n')
        if m>=201908: (origen/'input'/p.name).symlink_to(p)
        e.ruta('crudo',m).write_text('crudo')
    for m in cal.rango(201901,202004): e.ruta('etiquetas',m).write_text('target')
    for m in cal.rango(201908,201912): (e.raiz/'logs'/f'replay_{m}.json').write_text('{}')
    for m in cal.rango(202001,202006):
        (e.raiz/'logs'/f'ciclo_{m}.json').write_text(json.dumps({'mes':m,'stacking':{'activo':True}}))
        (origen/'output'/f'churn_{m}.csv').write_text('entrega')
    (e.raiz/'esquema/esquema.json').write_text(json.dumps({'variables':['mcuentas_saldo']}))
    spec=M.cargar_spec(cfg); seleccion,_=L.seleccionar(['mcuentas_saldo'],spec)
    cache=huella('longitudinal',L.VERSION,cfg['roturas'],cfg['columnas'],cfg['calendario']['primer_mes'],spec,seleccion,str(e.raiz.resolve()))
    p=e.ruta('longitudinal',202006,cache); p.parent.mkdir(parents=True); p.write_text('cache')
    mod.migrar(origen,datos)
    assert not (destino/'input/202006.csv').is_symlink()
    assert (origen/'input/202006.csv').is_symlink()
    assert (destino/'estado/.identidad_fuente.json').exists()
    (destino/'estado/crudo/202006.parquet').write_text('copia modificada')
    assert (origen/'estado/crudo/202006.parquet').read_text()=='crudo'
    import pytest
    with pytest.raises(ValueError,match='Destino no vacío'): mod.migrar(origen,datos)
