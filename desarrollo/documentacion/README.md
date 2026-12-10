# churn-pipeline-v4

Pipeline mensual de predicción de BAJA+2, versión final: solo las decisiones adoptadas (ver `DECISIONES.md`).
Cada mes: procesa el archivo nuevo (detecta y trata variables rotas), reentrena v3 y v4, combina sus scores con
un stacking logístico y envía a los clientes con probabilidad de BAJA+2 >= 2,5 %.

## Cambio respecto de v3

Variables anuladas por rotura: en v3 quedaban NA en el propio mes y en los rezagos de los dos meses siguientes, y
el modelo las leía como "cliente nuevo", bajando la escala de los scores (en 202007 el umbral enviaba a 1.225
clientes). En v4 toman el último valor válido del cliente. En la muestra de 5.000 clientes, la media de los scores
de v3 en 202006 y 202007 queda en el rango de los meses normales (antes caía unas 5 y 20 veces).

## Agregado sobre v4: tope de envíos y tablero por mes

- **Tope de envíos.** El umbral de 2,5 % supone que la escala del stacking del mes es la de los meses con que se
  entrenó. Ahora la cantidad que da el umbral se compara con una cantidad de referencia que solo depende del orden:
  la fracción del respaldo, la que maximizó la ganancia del promedio en los últimos 3 meses maduros. Si queda
  dentro de la banda `[entrega].tope_min`–`tope_max` (0,5–1,5 veces la referencia), manda el umbral, como antes. Si
  queda afuera, se envía la referencia ordenando por el stacking (`estrategia = "stacking_tope"`), y queda en
  `estado/logs/eventos.jsonl`. Cada decisión guarda las dos cantidades (`envios_umbral`, `envios_referencia`).
- **Tablero por mes.** Cada ciclo guarda `output/tableros/dashboard_<mes>.html` (y `monitoreo_<mes>.csv`) con lo
  que se sabía al procesar ese mes; no se pisa con los meses siguientes. `output/dashboard.html` es la copia del
  último. Para rehacer los tableros de una caminata ya corrida, sin reentrenar:
  ```bash
  uv run churn4 --raiz prueba dashboard --mes 202001 202002 202003 202004 202005 202006
  ```

## Instalación

```bash
uv sync
uv run pytest          # 50 pruebas con datos sintéticos (temporalidad, roturas, ciclo completo)
```

## Correr todo

Los comandos usan `--raiz <carpeta>`: la carpeta que contiene `input/` (un `<yyyymm>.csv` por mes). Ahí se crean
`estado/` y `output/`. Ninguna de las tres se versiona. Los meses de la evaluación en vivo (202007, 202008,
202009) **no** van en `input/` hasta que los entreguen: el pipeline nunca los necesita antes.

1. **Datos hasta 201907** (ingesta, target, roturas, features):
   ```bash
   uv run churn4 --raiz prueba caminata-datos --desde 201901 --hasta 201907
   ```
2. **Hiperparámetros.** Reutilizar una búsqueda ya hecha (carpeta con `v3/elegido.json` y `v4/elegido.json`):
   ```bash
   uv run churn4 --raiz prueba importar-hiperparametros --desde <carpeta>/estado/hpo
   ```
   O repetir la búsqueda (unas 10 horas por modelo; necesita los datos hasta 201908):
   ```bash
   uv run churn4 --raiz prueba caminata-datos --desde 201908 --hasta 201908
   caffeinate -i uv run churn4 --raiz prueba hpo-baja1 --variante v3
   caffeinate -i uv run churn4 --raiz prueba hpo --variante v3 --baja1-fija
   caffeinate -i uv run churn4 --raiz prueba hpo-baja1 --variante v4
   caffeinate -i uv run churn4 --raiz prueba hpo --variante v4 --baja1-fija
   ```
3. **Caminata hasta el último mes disponible antes de la evaluación** (el primer mes calcula además los scores de
   201905-06 que usa el respaldo):
   ```bash
   caffeinate -i uv run churn4 --raiz prueba caminata --desde 201908 --hasta 202006
   ```
4. **En vivo**, cuando entregan cada mes: copiar el archivo a `prueba/input/<yyyymm>.csv` y correr ese mes.
   ```bash
   uv run churn4 --raiz prueba mes --mes 202007
   ```
   La entrega queda en `prueba/output/churn_202007.csv`. Repetir con 202008 y 202009, en orden.

## Dashboard

`output/tableros/dashboard_<mes>.html` (y la tabla `monitoreo_<mes>.csv`) se generan al final de cada `mes` y de
cada mes de la `caminata`, con lo que se sabía ese mes; `output/dashboard.html` y `output/monitoreo.csv` son la copia
del último. Muestran desde 202001 (`[dashboard].desde`). Muestra por mes: ganancia realizada y máxima posible, AUC
contra BAJA+2 (stacking, promedio, v3 y v4), porcentaje de clientes contactados, variables marcadas por el detector
de roturas, PSI del score y de las variables contra el mes anterior, tiempos y una tabla completa. Los meses cuyo
target todavía no se conoce figuran como pendientes. Solo lee lo guardado en `estado/`; para regenerarlo a mano
(sin `--mes`: con todo lo guardado; con `--mes`: la foto de esos meses):
```bash
uv run churn4 --raiz prueba dashboard
uv run churn4 --raiz prueba dashboard --mes 202006
```

## Diagnóstico de escala de los scores

Resumen agregado (sin clientes) de la distribución de scores por mes, correlación entre meses, coeficientes del
stacking y roturas:
```bash
uv run python herramientas/diagnostico_scores.py prueba/estado 202004 202007
```

## Salidas

| Ruta | Contenido |
| --- | --- |
| `output/churn_<mes>.csv` | Entrega: `numero_de_cliente, probabilidad, enviar` |
| `output/tableros/dashboard_<mes>.html`, `monitoreo_<mes>.csv` | Tablero de cada mes, con lo que se sabía ese mes |
| `output/dashboard.html`, `output/monitoreo.csv` | Copia del tablero del último mes |
| `estado/reporte/ganancias.csv` | Por mes con target maduro: estrategia usada, envíos, aciertos, ganancia, máxima ganancia posible |
| `estado/decisiones/<mes>.json` | Estrategia del envío (stacking con umbral, stacking con tope o respaldo), envíos por umbral y de referencia, clientes |
| `estado/scores/<modelo>/<mes>.parquet` y `.json` | Scores de v3, v4, promedio y stacking, con su procedencia |
| `estado/diagnostico/<mes>.parquet` | Diagnóstico de roturas por variable |
| `estado/logs/ciclo_<mes>.json` | Tiempos por etapa, ventana, decisión |
| `estado/logs/eventos.jsonl` | Ventanas incompletas y otros avisos |

Lo guardado no se sobrescribe: repetir un mes reutiliza lo hecho, y si cambió la configuración (semillas,
hiperparámetros, features) el comando avisa y se detiene. Para empezar de cero, borrá `estado/` y `output/`.

## Módulos (`src/churn4/`)

| Módulo | Qué hace |
| --- | --- |
| `config.py` | Lee `config/config.toml` |
| `calendario.py` | Meses, ventana m-7..m-2, madurez del target |
| `almacen.py` | Estado en disco, escritura inmutable, vista por origen (impide leer el futuro) |
| `ingesta.py` | Valida y tipa el CSV |
| `target.py` | Clase por presencia; opciones de BAJA+1 |
| `roturas.py` | Detección y tratamiento de variables rotas |
| `features.py` | Features v3 y v4 |
| `modelos.py` | Matrices, curva de ganancia, parámetros de LightGBM |
| `hpo.py` | Búsqueda de hiperparámetros (dos etapas) |
| `produccion.py` | v3, v4, promedio, decisión de envío, entrega y reporte |
| `stacking.py` | Stacking logístico |
| `dashboard.py` | Dashboard HTML desde el estado guardado |
| `ciclo.py` | Ciclo mensual con tiempos por etapa |
| `cli.py` | Comandos |
