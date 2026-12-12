# Pipeline mensual de churn bancario

Pipeline de  aprendizaje automático para anticipar **BAJA+2**, estimar el riesgo de baja de cada cliente y seleccionar una campaña de contactos según su rentabilidad esperada. El sistema simula una puesta en producción mensual: incorpora los datos nuevos, reconstruye las etiquetas que ya pueden conocerse, controla la calidad de los datos, reentrena los modelos y actualiza un reporte acumulativo.

La solución combina tres variantes de LightGBM (v3, v4 y v5) mediante una regresión logística regularizada (*stacking*). Se comparan estrategias alternativas, pero se genera una única recomendación oficial por cliente. La ejecución se realiza localmente, mediante scripts de Python y Bash, sin necesidad de un servicio externo.

**Configuración de entrega:** `config/caminata_hist_3sem_h6.toml`.  
**Comando principal:** `./ejecutar YYYYMM` para julio, agosto y septiembre de 2020.  
**Reporte:** `output/dashboard_caminata.html`.

## Contenido

- [Instalación y ejecución](#1-instalación-y-ejecución)
- [Entradas, salidas y estructura](#2-entradas-salidas-y-estructura)
- [Target y disponibilidad temporal](#3-target-y-disponibilidad-temporal)
- [Flujo mensual](#4-flujo-mensual)
- [Calidad de datos y variables predictoras](#5-calidad-de-datos-y-variables-predictoras)
- [Modelos e hiperparámetros](#6-modelos-e-hiperparámetros)
- [Stacking y estrategias alternativas](#7-stacking-y-estrategias-alternativas)
- [Selección económica](#8-selección-económica)
- [Evaluación y dashboard](#9-evaluación-y-dashboard)
- [Stack tecnológico y reproducibilidad](#10-stack-tecnológico-y-reproducibilidad)
- [Verificaciones y resolución de problemas](#11-verificaciones-y-resolución-de-problemas)
- [Alcance y limitaciones](#12-alcance-y-limitaciones)

## 1. Instalación y ejecución

### Requisitos

- Python >= 3.11, conforme a `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/) para instalar y ejecutar las dependencias fijadas en `uv.lock`.
- Bash y un entorno compatible con LightGBM; en macOS puede ser necesario instalar OpenMP (`brew install libomp` si se dispone de Homebrew).
- Espacio suficiente para los CSV, los archivos Parquet intermedios y el entorno virtual. El estado de la caminata hasta junio de 2020 ocupa aproximadamente 7,1 GiB, sin contar los CSV originales ni el entorno.

Clonar el repositorio de GitHub o descargar y descomprimir su código. Abrir una terminal en la raíz de la carpeta descargada (la que contiene `pyproject.toml`) y ejecutar:

```bash
chmod +x ejecutar
uv sync --locked
uv run --locked pytest
```

No hace falta instalar manualmente pandas, LightGBM u Optuna por separado. No se incluye `.venv/` en el repositorio. La configuración utiliza seis hilos y tres semillas por modelo.

### Inicializar la caminata desde cero

El repositorio no contiene los datos bancarios. Para reproducir la caminata se necesita obtener los CSV históricos autorizados y colocarlos en un directorio privado, con nombres `201901.csv`, `201902.csv`, etc., hasta el corte seleccionado. No es necesario repetir la optimización con Optuna: se incluyen los hiperparámetros elegidos y sus resultados agregados.

Con las carpetas operativas vacías:

```bash
./ejecutar --inicializar --datos /ruta/a/csv_historicos --hasta 202006
```

El script incorpora los meses en orden, construye las etiquetas maduras, reconstruye los scores de agosto a diciembre de 2019 y ejecuta la caminata de 2020 hasta el corte. `--hasta` admite enero a junio de 2020. Los scores auxiliares de desarrollo de mayo/junio de 2019 se reconstruyen, pero no se utilizan para entrenar el stacking. Durante 2019 no se emiten entregas oficiales en esta inicialización.

La inicialización completa es una operación previa a la evaluación mensual y no equivale a un ciclo de 15 minutos. Si se interrumpe, conservar el estado y reanudar con los mismos argumentos y datos; no editar los archivos internos. Pueden existir diferencias numéricas entre plataformas. Una vez inicializado el proyecto hasta junio, continuar con los meses nuevos siguiendo las instrucciones del apartado siguiente.

### Procesar un mes nuevo durante la evaluación

Si el proyecto ya está inicializado hasta junio, este es el único procedimiento necesario:

1. Guardar el CSV recibido directamente en `input/` (por ejemplo, `input/202007.csv`). Incorporar un mes por vez; no copiar meses futuros por adelantado.
2. Abrir la terminal en la raíz del proyecto y ejecutar el comando del mes correspondiente.
3. Consultar el CSV y el dashboard generado automáticamente. No es necesario volver a renderizar el reporte.

| Archivo recibido | Comando | Predicciones nuevas | Evaluación nueva |
|---|---|---|---|
| `202007.csv` | `./ejecutar 202007` | Julio | Mayo |
| `202008.csv` | `./ejecutar 202008` | Agosto | Junio |
| `202009.csv` | `./ejecutar 202009` | Septiembre | Julio |

Ejemplo en macOS, desde la raíz del repositorio:

```bash
# Después de copiar 202007.csv a input/:
./ejecutar 202007
open output/
open output/dashboard_caminata.html
```

El ejecutable impide procesar un ciclo terminado y verifica la secuencia mensual, la configuración congelada y que no haya archivos futuros en `input/`. En macOS utiliza `caffeinate` cuando está disponible, para evitar el reposo por inactividad. No ejecutar dos ciclos simultáneamente sobre el mismo estado.

Para actualizar únicamente el dashboard:

```bash
./ejecutar --dashboard
```

Este comando lee los artefactos persistidos y no vuelve a ajustar modelos ni a seleccionar clientes.

## 2. Entradas, salidas y estructura

### Archivo de entrada

| Propiedad | Especificación |
|---|---|
| Carpeta | `input/` |
| Nombre | `YYYYMM.csv`, por ejemplo `202007.csv` |
| Formato | CSV separado por comas, con encabezado |
| Identificador | `numero_de_cliente`, único dentro de cada mes |
| Mes | `foto_mes`, coherente con el nombre del archivo |
| Target | Sin `clase_ternaria`: las etiquetas se reconstruyen dentro del pipeline |

El esquema de variables se fija a partir del primer archivo. Las columnas faltantes se informan y se completan con NA; las columnas nuevas se ignoran para mantener el esquema. Si se recibe accidentalmente una columna de clase, se descarta y se registra; la consigna exige entradas sin clase.

### Archivo de salida

`output/churn_YYYYMM.csv`: CSV separado por comas, con encabezado y una fila por cliente presente en el mes. Ejemplo ficticio:

```csv
numero_de_cliente,probabilidad,enviar
100001,0.083,1
100002,0.004,0
100003,0.037,1
100004,0.012,0
```

- `probabilidad`: estimación final de riesgo de BAJA+2 obtenida con el stacking principal cuando está activo. Se redondea a ocho decimales al exportar.
- `enviar`: 1 si se selecciona al cliente, 0 en caso contrario. La decisión se calcula con el score sin redondear.
- Si el stacking no dispone de suficientes meses admisibles, se utiliza el ranking de respaldo; en ese caso el campo `probabilidad` contiene el score combinado, no necesariamente una probabilidad calibrada de BAJA+2.

### Organización del proyecto

```text
churn-pipeline/
├── README.md
├── METODOLOGIA.md
├── ejecutar                  # Interfaz principal
├── dashboard.py              # Reporte de presentación
├── pyproject.toml            # Dependencias y configuración del proyecto
├── uv.lock                   # Versiones fijadas
├── .gitignore
├── config/
│   ├── caminata_hist_3sem_h6.toml
│   ├── longitudinal.toml
│   └── hpo/                  # Hiperparámetros elegidos y métricas agregadas
├── src/churn4/                # Código del pipeline
├── scripts/                  # Inicialización y utilidades de estado
├── tests/                    # Pruebas automatizadas
├── herramientas/             # Utilidades auxiliares
├── desarrollo/               # Historial de experimentación
├── input/                    # CSV originales (privados)
├── estado/                   # Datos intermedios, scores, etiquetas y logs (privados)
└── output/                   # Entregas y reportes (privados)
```

Las configuraciones históricas y fragmentos que permanecen en `config/` también sirven a las pruebas. El ejecutable selecciona explícitamente la configuración definitiva. Los parches y scripts de `desarrollo/` documentan las alternativas exploradas; algunos conservan rutas históricas y no son necesarios para ejecutar el pipeline. No volver a aplicar los parches: el código ya los incorpora.

## 3. Target y disponibilidad temporal

El objetivo es predecir la ausencia del cliente dentro de dos meses, diferenciándola de una baja inmediata. Para cada cliente presente en el mes `m`, se compara su presencia en los dos archivos siguientes:

| Presente en m+1 | Presente en m+2 | Clase en m |
|---|---|---|
| No | Cualquiera | BAJA+1 |
| Sí | No | BAJA+2 |
| Sí | Sí | CONTINUA |

Esta definición es operativa: la baja se infiere de la ausencia en los archivos, no de una confirmación externa de cancelación contractual. El target solo se materializa cuando ambos archivos posteriores están disponibles. Un target desconocido no se convierte en una clase negativa.

**Ejemplo:** al incorporar julio de 2020 se completa el target de mayo, se evalúan las predicciones congeladas de mayo y se genera una predicción nueva para julio, que se podrá evaluar recién en septiembre.

La ventana de LightGBM contiene seis meses calendario con etiquetas maduras, de `m−7` a `m−2` inclusive. El mes `m−1` no se utiliza como fila de entrenamiento supervisado porque su etiqueta todavía no está completa, aunque sus variables sí pueden servir como rezagos para construir las features del mes actual.

| Predicción | Ventana de entrenamiento de LightGBM | Evaluación disponible en |
|---|---|---|
| Enero 2020 | Junio–noviembre 2019 | Marzo 2020 |
| Febrero 2020 | Julio–diciembre 2019 | Abril 2020 |
| Marzo 2020 | Agosto 2019–enero 2020 | Mayo 2020 |
| Abril 2020 | Septiembre 2019–febrero 2020 | Junio 2020 |
| Mayo 2020 | Octubre 2019–marzo 2020 | Julio 2020 |
| Junio 2020 | Noviembre 2019–abril 2020 | Agosto 2020 |
| Julio 2020 | Diciembre 2019–mayo 2020 | Septiembre 2020 |
| Agosto 2020 | Enero–junio 2020 | Octubre 2020 |
| Septiembre 2020 | Febrero–julio 2020 | Noviembre 2020 |

La unidad de análisis es cliente-mes. Un mismo cliente puede aparecer en varios meses, como sucede en la operación bancaria real. La separación de entrenamiento y evaluación es temporal, no una partición aleatoria de filas.

## 4. Flujo mensual

```mermaid
flowchart TD
    A[CSV del nuevo mes] --> B[Validación e ingesta]
    B --> C[Reconstrucción del target maduro m-2]
    C --> D[Diagnóstico y tratamiento de datos]
    D --> E[Construcción de features]
    E --> F[Entrenamiento de v3, v4 y v5]
    F --> G[Scores del mes actual]
    H[Scores históricos y etiquetas maduras] --> I[Entrenamiento del stacking - Reg. logística]
    G --> J[Predicción del stacking]
    I --> J
    J --> K[Umbral económico y decisión]
    K --> L[CSV de entrega]
    K --> M[Dashboard - reporte acumulativo]
    C --> M
    D --> M
```

El código valida el archivo y persiste los datos. Luego actualiza las etiquetas disponibles, diagnostica y trata las variables del nuevo mes y prepara las matrices de entrenamiento y predicción. Ajusta los tres LightGBM con tres semillas cada uno (nueve entrenamientos), promedia las predicciones dentro de cada variante y ajusta el metamodelo con scores de meses anteriores. Finalmente, calcula la decisión económica, guarda la entrega, evalúa los meses que acaban de madurar y regenera el reporte.

Las matrices y scores persistidos se reutilizan cuando corresponde; no se reconstruye toda la historia en cada ciclo. Los artefactos internos contienen información para verificar la procedencia temporal y la compatibilidad de la configuración.

## 5. Calidad de datos y variables predictoras

### Diagnóstico de variables rotas

El pipeline compara cada variable con su comportamiento histórico disponible al momento de la decisión. Entre las señales consideradas se encuentran:

- Constancia, columnas faltantes y valores no convertibles.
- Cambios en las proporciones de ceros y NA, y transiciones de valores dentro de un mismo cliente.
- Posibles cambios de escala, recodificaciones y cambios distribucionales (PSI).

Las reglas y umbrales se encuentran en `[roturas]` de la configuración. Por ejemplo, un aumento de ceros/NA de 30 puntos porcentuales o un aumento de NA de 25 puntos son señales a considerar junto con las restantes condiciones del detector. Se requieren referencias históricas suficientes para las reglas relativas. Un cero o NA aislado no constituye un error.

| Nivel | Interpretación operativa |
|---|---|
| Confirmada | Cumple las reglas de rotura; se aplica el tratamiento previsto. |
| Probable | Hay evidencia insuficiente para confirmar la rotura; se monitorea. |
| Drift | Cambio distribucional sin confirmación de rotura. |
| OK | No se detecta un problema según las reglas. |

Los tratamientos incluyen `na_mes` (anular la variable en el mes), `reescalar` (corregir cambios de escala respaldados por las señales) y `ceros_a_na` (cuando hay evidencia de recodificación de NA como cero y los ceros legítimos son poco frecuentes). El diagnóstico se conserva antes de tratar las roturas. Para las features de v3/v4, una variable anulada puede recuperar el valor del último mes válido de ese cliente, hasta dos meses hacia atrás según la configuración; si no existe valor disponible, permanece NA. Esto no equivale a imputar todos los faltantes ni a corregir arbitrariamente los ceros.

### Feature engineering y diversidad de modelos

| Variante | Representación | Motivación |
|---|---|---|
| v3 | Variables bancarias originales, rezagos de 1 y 2 meses y diferencias respecto del mes actual. | Representar niveles absolutos y cambios recientes. |
| v4 | Variables monetarias transformadas en percentiles dentro del mes, con rezagos y diferencias; conserva ceros y NA. | Reducir sensibilidad a variaciones de escala y representar la posición relativa del cliente. |
| v5 | Features de v3 más estadísticas longitudinales de hasta seis meses sobre montos, cantidades e indicadores seleccionados. | Representar trayectorias, persistencia y cambios de comportamiento individual. |

Ejemplo: un saldo actual bajo puede ser habitual en un cliente, pero una caída sostenida respecto de sus propios saldos anteriores puede aportar información distinta. V5 complementa las diferencias de corto plazo con estadísticas de la trayectoria. La lista semántica de variables longitudinales está en `config/longitudinal.toml`; no se seleccionan variables nuevas observando las etiquetas de los meses futuros.

## 6. Modelos e hiperparámetros

### Modelos base y tratamiento de BAJA+1

Los modelos base utilizan LightGBM con objetivo binario y boosting de árboles (GBDT). BAJA+2 se codifica como positiva con peso 1; CONTINUA como negativa con peso 1. Para BAJA+1 se probaron diferentes tratamientos y se seleccionó incluirla como positiva con peso reducido: 0,50 en v3/v5 y 0,25 en v4.

El objetivo de este tratamiento es aprovechar señales relacionadas con bajas próximas sin asignarles el mismo peso que a BAJA+2. La consecuencia es que los scores de LightGBM no deben interpretarse directamente como probabilidades calibradas de BAJA+2. El metamodelo sí utiliza BAJA+2 como target binario específico.

### Optimización histórica (HPO)

La búsqueda se realizó con datos de 2019. Se utilizaron dos folds de validación temporal, de modo que cada configuración se evaluara sobre ambos meses y no se eligiera un conjunto distinto de hiperparámetros por fold.

| Fold | Entrenamiento | Validación | Etiquetas de validación disponibles en |
|---|---|---|---|
| 1 | Enero–marzo 2019 | Mayo 2019 | Julio 2019 |
| 2 | Enero–abril 2019 | Junio 2019 | Agosto 2019 |

Se compararon tratamientos de BAJA+1 y se realizaron 40 trials de Optuna por variante base, con cinco semillas por trial y fold. El objetivo fue maximizar la suma de ganancias de validación suavizadas. Se aplicaron dos suavizados: un promedio móvil sobre la curva de ganancia según la cantidad de contactos (ventana aproximada del 1,5 % de la cartera de validación) y otro sobre las iteraciones de boosting (25 iteraciones) para elegir la cantidad de árboles. Esto evita depender exclusivamente de picos aislados en el punto de corte o en la cantidad de árboles.

Entre los trials dentro de una tolerancia de $2 millones por fold respecto del mejor resultado conjunto ($4 millones en total), se seleccionó el de menor tiempo computacional. Los hiperparámetros quedaron disponibles a partir de agosto de 2019. No se repite esta búsqueda durante la caminata de 2020.

| Hiperparámetro | v3 y v5 | v4 |
|---|---:|---:|
| Learning rate | 0,020357 | 0,026235 |
| Num leaves | 247 | 309 |
| Min data fraction | 0,0018275 | 0,00413665 |
| Feature fraction | 0,614761 | 0,766427 |
| Bagging fraction | 0,785088 | 0,630482 |
| Árboles | 378 | 341 |
| Peso de BAJA+1 | 0,50 | 0,25 |

Los valores de la tabla están redondeados; los exactos se encuentran en `config/hpo/v3/elegido.json` y `config/hpo/v4/elegido.json`. V5 hereda los hiperparámetros de v3, sin una búsqueda independiente. Los CSV de HPO incluidos permiten revisar los trials y criterios de elección.

### Reentrenamiento mensual y semillas

Los hiperparámetros quedan fijos, pero los árboles se ajustan nuevamente con la ventana madura de seis meses en cada ciclo. Se utilizan las semillas 200003, 201003 y 202003 por modelo y seis hilos. Las tres predicciones de cada variante se promedian para reducir la variabilidad estocástica; quedan tres scores por cliente. No son nueve estrategias de envío independientes.

## 7. Stacking y estrategias alternativas

### Reconstrucción de predicciones históricas

Para inicializar el metamodelo antes de enero de 2020, se reconstruyeron los scores de agosto a diciembre de 2019 con los mismos modelos, hiperparámetros y semillas de la caminata definitiva. Cada score histórico se obtiene fuera de muestra con su ventana temporal correspondiente:

| Predicción histórica | Entrenamiento de los modelos base | Target madura en |
|---|---|---|
| Agosto 2019 | Enero–junio 2019 | Octubre 2019 |
| Septiembre 2019 | Febrero–julio 2019 | Noviembre 2019 |
| Octubre 2019 | Marzo–agosto 2019 | Diciembre 2019 |
| Noviembre 2019 | Abril–septiembre 2019 | Enero 2020 |
| Diciembre 2019 | Mayo–octubre 2019 | Febrero 2020 |

Estos scores se registran con procedencia `replay`, diferenciados de los scores de desarrollo y de producción. Los scores auxiliares de HPO no se admiten como datos de entrenamiento del stacking. Se verifica que los scores admisibles se hayan generado con meses de entrenamiento maduros y configuración compatible. La decisión de realizar esta reconstrucción fue retrospectiva (ver limitaciones).

### Cómo se combinan los modelos

El stacking contemporáneo es una regresión logística regularizada que utiliza como predictores los scores de v3, v4 y v5, y como target `1` para BAJA+2 y `0` para el resto. Se ajusta con entre tres y seis meses de scores históricos con etiquetas maduras. En enero utiliza agosto–noviembre de 2019; en julio, diciembre de 2019–mayo de 2020.

Para cada score `s`, primero se acota a `[0.000001, 0.999999]` para evitar infinitos y se transforma mediante logit:

```math
\operatorname{logit}(s)=\ln\left(\frac{s}{1-s}\right)
```

Se estandarizan los logits con la media y desviación estándar del conjunto de ajuste (ponderadas en las variantes robustas). La regresión logística aprende un intercepto y un coeficiente por predictor, con penalización L2 de `0.0001 × n` sobre los coeficientes; el intercepto no se penaliza. Para un cliente del mes actual se aplican exactamente las mismas transformaciones y los coeficientes aprendidos:

```math
z=\beta_0+\beta_3 x_3+\beta_4 x_4+\beta_5 x_5
```

```math
\hat p=\frac{1}{1+e^{-z}}
```

La regresión logística no produce primero una probabilidad que se promedia con los scores actuales: **los scores actuales son sus predictores y la salida logística es la estimación final**. Los coeficientes se reajustan cada mes. La calibración es una propiedad que debe verificarse empíricamente, no una garantía por utilizar logística.

### Cuatro variantes del metamodelo

| Estrategia | Predictores | Peso de meses anómalos |
|---|---|---|
| Contemporáneo adaptativo (principal) | Scores del mes actual | 1 |
| Contemporáneo robusto | Scores del mes actual | 0,25 |
| Temporal adaptativo | Scores actuales, rezagos 1–2 e indicadores de faltantes | 1 |
| Temporal robusto | Igual al temporal adaptativo | 0,25 |

En las variantes temporales, si no existe un score rezagado para un cliente, se utiliza su logit actual en esa posición y se agrega un indicador de ausencia. Esto evita excluir clientes nuevos. En las variantes robustas, el peso 0,25 se aplica a las filas de los meses señalados como anómalos; los meses normales conservan peso 1 antes de la normalización de pesos.

El detector de prevalencia utiliza la mediana de hasta seis meses anteriores maduros (mínimo tres). Un cociente entre prevalencia del mes diagnosticado y referencia inferior a 0,5 o superior a 2 señala una anomalía. No se modifican etiquetas ni se incorpora una regla específica para la pandemia. La variante principal conserva el peso completo de todos los meses; las robustas permiten evaluar una estrategia alternativa ante cambios bruscos.

Solo el contemporáneo adaptativo determina la entrega oficial. Las otras variantes se ajustan y puntúan para comparar su desempeño sin producir contactos adicionales. También se conserva el promedio simple de v3/v4/v5 y las referencias históricas de cantidad de contactos como diagnóstico o respaldo si el stacking no está activo. En la política definitiva no se impone un tope obligatorio de envíos mientras el stacking esté activo.

## 8. Selección económica

La función de ganancia de la consigna asigna $1.072.500 netos por contactar un BAJA+2 y −$27.500 por contactar a cualquier otro cliente. No contactar tiene ganancia cero. Si `p` es la probabilidad estimada de BAJA+2, la ganancia esperada de un contacto es:

```math
E(G)=1.072.500p-27.500(1-p)=1.100.000p-27.500
```

El punto de equilibrio es `27.500 / 1.100.000 = 0,025`. Por lo tanto, la política principal selecciona a quienes tienen probabilidad estimada **mayor o igual al 2,5 %**. La cantidad de contactos no se fija a priori: depende de las estimaciones del mes y de su calibración. En el punto de equilibrio el beneficio esperado es cero.

Ejemplo: si un cliente tiene riesgo estimado del 5 %, la ganancia esperada de contactarlo es $27.500. Con riesgo del 1 %, la ganancia esperada es −$16.500. Los valores son ilustrativos; las ganancias efectivas dependen del resultado observado.

Una vez maduro el target, la ganancia de la campaña se calcula como:

```math
G=1.100.000\,TP-27.500\,N_{contactos}
```

La evaluación es una simulación económica bajo la función dada, no una estimación causal del efecto de realizar una campaña real.

## 9. Evaluación y dashboard

El reporte `output/dashboard_caminata.html` es un HTML autocontenido (no requiere conexión a Internet). Se actualiza con cada ciclo mensual y distingue meses procesados, meses con target maduro y meses aún no recibidos. Los resultados pendientes se muestran como no disponibles, no como cero.

### Indicadores

| Indicador | Interpretación |
|---|---|
| Ganancia realizada | Ganancia según los clientes seleccionados y las bajas observadas. |
| Ganancia óptima a posteriori | Máxima ganancia al variar la cantidad de contactos en el ranking fijo del modelo, con las etiquetas ya conocidas. No interviene en la decisión del mes. |
| AUC ROC | Capacidad de ordenar casos BAJA+2 por encima de otros clientes. No mide calibración ni rentabilidad directamente. |
| Prevalencia | BAJA+2 reales / total de clientes del mes. |
| Precisión | Aciertos / clientes seleccionados. El equilibrio económico es 2,5 %. |
| Recall | Aciertos / BAJA+2 reales. |
| Lift | Precisión / prevalencia; mejora respecto de seleccionar al azar. |
| PSI | Population Stability Index: cuantifica diferencias de distribución; no prueba por sí mismo una rotura ni una caída de rendimiento. |

Dado el fuerte desbalance de clases, la accuracy no se utiliza como criterio principal: clasificar a todos como no BAJA+2 podría producir una accuracy alta sin identificar clientes de interés comercial.

### Organización del reporte actual

1. Resumen de la caminata y del último mes con target maduro (mes, ganancia, AUC, recall y precisión).
2. Resultados mensuales: gráfico conjunto de contactados, aciertos y prevalencia (cantidades y porcentaje en ejes separados); ganancia, AUC, precisión, lift, tabla económica y curvas de ganancia con los puntos real y óptimo a posteriori.
3. Calidad de datos: roturas confirmadas, probables y drift; PSI de variables y del score entregado; diagnóstico por variable con NA y ceros actuales e históricos, tipo de problema y tratamiento. La columna Top 10 identifica las variables con mayor señal predictiva univariada (`|AUC − 0,5|`) en el último mes maduro disponible al decidir. No equivale a importancia de variables de LightGBM. No se muestran porcentajes globales de NA y ceros porque su interpretación depende de cada variable.
4. Comparación de estrategias: contactos, aciertos, ganancia, AUC, precisión y recall de las cuatro variantes del stacking, cuando están disponibles los scores y las etiquetas.
5. Ejecución mensual: línea de tiempo de las ventanas de entrenamiento, mes predicho y duración registrada de cada ciclo.

El dashboard es de solo lectura respecto de las predicciones y decisiones. Los reportes internos `output/dashboard.html`, `output/monitoreo.csv` y `output/tableros/` se conservan como registros técnicos; el reporte de presentación es `output/dashboard_caminata.html`. La metodología está documentada aquí y en [METODOLOGIA.md](METODOLOGIA.md).

### Referencia de resultados hasta junio de 2020

La siguiente tabla resume la caminata histórica reconstruida y evaluada hasta el ingreso de junio. Es una fotografía de los resultados guardados, no una garantía de rendimiento futuro.

| Mes | Contactos | Aciertos | Ganancia ($ millones) | AUC entregado |
|---|---:|---:|---:|---:|
| Enero | 4.819 | 353 | 255,78 | 0,94358 |
| Febrero | 4.245 | 132 | 28,46 | 0,94991 |
| Marzo | 3.627 | 241 | 165,36 | 0,94629 |
| Abril | 3.445 | 246 | 175,86 | 0,93440 |
| Mayo | 2.973 | Pendiente | Pendiente | Pendiente |
| Junio | 2.697 | Pendiente | Pendiente | Pendiente |

Ganancia acumulada exacta enero–abril: **$625.460.000**. Mayo y junio se evaluarán con julio y agosto, respectivamente. Al cierre de septiembre, agosto y septiembre todavía tendrán su target pendiente.

## 10. Stack tecnológico y reproducibilidad

| Componente | Tecnología | Función |
|---|---|---|
| Lenguaje | Python | Implementación del pipeline. |
| Orquestación | Bash y Python | Ejecución manual de la secuencia mensual. |
| Dependencias | uv, `pyproject.toml`, `uv.lock` | Entorno reproducible. |
| Manipulación de datos | pandas, NumPy | Ingesta, etiquetas, variables y cálculos. |
| Persistencia | CSV, JSON, PyArrow/Parquet | Entradas, salidas, trazabilidad y datos intermedios. |
| Modelos base | LightGBM | Gradient boosting de árboles. |
| HPO | Optuna | Optimización histórica de hiperparámetros. |
| Stacking | NumPy | Regresión logística L2 implementada en el proyecto. |
| Reporte | HTML, CSS, SVG | Dashboard local autocontenido. |
| Versionado y pruebas | Git, pytest | Trazabilidad y verificación automatizada. |

### Módulos principales

| Archivo en `src/churn4/` | Responsabilidad |
|---|---|
| `cli.py`, `ciclo.py` | Interfaz y orquestación mensual. |
| `ingesta.py`, `target.py`, `calendario.py` | Validación, etiquetas y disponibilidad temporal. |
| `roturas.py`, `features.py`, `longitudinal.py` | Diagnóstico, tratamiento y construcción de variables. |
| `hpo.py`, `modelos.py`, `produccion.py`, `modelos_extendidos.py` | Optimización histórica, modelos base, scores y entregas. |
| `stacking_general.py`, `prevalencia.py` | Metamodelos y detector de anomalías del target. |
| `integracion.py`, `envios_robustos.py` | Política integrada y alternativas de contacto. |
| `almacen.py`, `config.py` | Persistencia, vistas temporales y huellas de configuración. |
| `dashboard.py` | Monitoreo técnico interno (distinto del `dashboard.py` de la raíz). |

### Qué permanece fijo y qué cambia

| Fijo durante la caminata | Se actualiza con cada mes |
|---|---|
| Arquitectura y configuración de modelos | Árboles entrenados de los modelos base |
| Hiperparámetros y cantidad de árboles | Coeficientes del stacking |
| Semillas, hilos y reglas de features | Valores de las features y nuevos scores |
| Ventanas y reglas de detección | Etiquetas maduras y diagnóstico de variables |
| Umbral económico y estrategia principal | Clientes seleccionados, métricas y reporte |


## 11. Verificaciones y resolución de problemas

El proyecto incluye pruebas automatizadas con datos sintéticos para los componentes predictivos, la disponibilidad temporal, la configuración y la portabilidad. Ejecutarlas con `uv run --locked pytest`. La prueba integral con datos reales y un mes nuevo debe realizarse en la máquina de evaluación.

| Situación | Acción |
|---|---|
| Falta el CSV | Comprobar nombre, extensión y ubicación en `input/`. |
| Hay meses futuros en `input/` | No iniciar el ciclo; retirar los archivos que aún no corresponde procesar. |
| Mes ya procesado | No borrar el log ni volver a entrenar. Consultar la entrega y usar `--dashboard` si es necesario. |
| Configuración incompatible | Conservar el estado y comprobar que el TOML y los hiperparámetros coincidan con la versión definitiva. |
| Falló solamente el dashboard después de generar la entrega | Ejecutar `./ejecutar --dashboard`. |
| Falta el monitoreo técnico del último mes | Regenerar el reporte interno con el comando indicado debajo y luego actualizar el dashboard de presentación. |
| Fallo a mitad del entrenamiento | Conservar logs y estado, identificar la etapa que falló y comprobar los artefactos antes de reanudar; no borrar ni editar el estado a mano. |

Regeneración del monitoreo técnico (ejemplo de julio, solo si ya terminó el ciclo):

```bash
uv run --locked churn4 --config config/caminata_hist_3sem_h6.toml --raiz . dashboard --mes 202007
./ejecutar --dashboard
```

Para inspeccionar un ciclo terminado:

```bash
cat estado/logs/ciclo_202007.json
```

Antes de la evaluación, conviene probar un mes simulado en una **copia independiente** del proyecto ya inicializado, incluidos sus archivos privados y un entorno funcional. No utilizar enlaces duros ni un alias al estado oficial. La prueba debe confirmar que el CSV tiene una fila por cliente, probabilidades finitas, `enviar` binario, reporte actualizado, ausencia de modificaciones en el proyecto oficial y duración dentro del límite. Las métricas de un mes ficticio no constituyen una evaluación de rendimiento. No incorporar ese mes al estado oficial.

## 12. Alcance y limitaciones

- **Tiempo máximo:** la consigna fija 15 minutos por mes desde la copia del CSV en `input/` hasta que están disponibles tanto el archivo de entrega como el reporte actualizado. El ejecutable utiliza `/usr/bin/time -p` para medir el comando completo (`real`, en segundos), incluido el dashboard de presentación; no incluye la copia previa del archivo. Los tiempos internos del gráfico corresponden al ciclo del pipeline, no necesariamente al tiempo integral. Es necesario comprobar el límite con datos reales, incluyendo la copia y el reporte actualizado. No se garantiza un tiempo máximo para cualquier equipo o mes.
- **Separación temporal:** los ajustes mensuales solo utilizan etiquetas maduras y predictores disponibles al momento de la predicción. Los resultados de agosto y septiembre de 2020 no maduran durante la evaluación hasta septiembre.
- **Validación y calibración:** el AUC elevado no asegura buena calibración ni una selección rentable. Los cambios de prevalencia y las roturas pueden afectar las probabilidades y la decisión económica. Las variantes alternativas permiten estudiar esa sensibilidad.
- **Portabilidad:** se fijaron dependencias y se conservaron pruebas sintéticas; la inicialización y la ejecución mensual con datos reales, así como el tiempo integral, deben verificarse en el equipo de evaluación. No se promete igualdad bit a bit al reconstruir en otra plataforma.

Para más información sobre las decisiones de diseño, consultar [METODOLOGIA.md](METODOLOGIA.md) y el historial conservado en `desarrollo/`.
