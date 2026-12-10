import importlib.util
from pathlib import Path
import shutil
import tomllib
import pytest
from churn4.config import RAIZ, cargar
from churn4 import ciclo


def importar(nombre):
    spec=importlib.util.spec_from_file_location(nombre,RAIZ/'desarrollo/scripts_experimentales'/(nombre+'.py'))
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_preparar_config(tmp_path):
    mod=importar('preparar_config_final')
    for f in ('config.toml','stacking_experimental.toml','envios_experimental.toml','integracion_experimental.toml'):
        shutil.copy(RAIZ/'config'/f,tmp_path/f)
    base=tmp_path/'config.toml'; out=tmp_path/'final.toml'
    mod.preparar(base,out,8)
    cfg=cargar(out)
    assert cfg['produccion']['semillas']==3 and cfg['hpo']==cargar(base)['hpo']
    assert cfg['integracion']['hilos']==8 and cfg['integracion']['stacking_principal']=='contemporaneo'
    with pytest.raises(FileExistsError): mod.preparar(base,out,6)
    assert cargar(out)==cfg


def test_snapshot_corte_y_copia(tmp_path):
    mod=importar('benchmark_final_2019'); f=tmp_path/'fuente'; d=tmp_path/'copia'
    for rel in ('crudo/201909.parquet','crudo/201910.parquet','etiquetas/201907.parquet','etiquetas/201908.parquet',
                'scores/v3/201905.parquet','scores/v4/201905.parquet','scores/promedio/201905.parquet',
                'scores/v3/201906.parquet','scores/v4/201906.parquet','scores/promedio/201906.parquet',
                'features/v3_o201908_x/201909.parquet','features/v3_o201911_x/201909.parquet'):
        p=f/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('original')
    mod.snapshot(f,d,201910,cargar())
    assert not (d/'crudo/201910.parquet').exists()
    assert not (d/'etiquetas/201908.parquet').exists()
    assert not (d/'features/v3_o201911_x').exists()
    assert (d/'etiquetas/201907.parquet').exists()
    (d/'crudo/201909.parquet').write_text('nuevo')
    assert (f/'crudo/201909.parquet').read_text()=='original'


def test_hilos_fijos(tmp_path):
    cfg=cargar(); cfg.update(cargar(RAIZ/'config/stacking_experimental.toml'))
    cfg.update(cargar(RAIZ/'config/integracion_experimental.toml'))
    cfg['integracion']['hilos']=8
    with pytest.raises(ValueError,match='hilos incompatible'):
        ciclo.ciclo_mensual(None,cfg,202001,tmp_path/'input',tmp_path/'out',6)
