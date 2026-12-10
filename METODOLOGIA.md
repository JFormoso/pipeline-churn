# Metodología de la caminata

## Definición del target y temporalidad

Para un cliente presente en el mes j: BAJA+1 si no aparece en j+1; BAJA+2 si aparece en j+1 y no aparece en j+2; CONTINUA si aparece en ambos. La etiqueta madura al ingresar j+2. No se imputan como negativos los targets desconocidos. Para predecir m, la ventana de entrenamiento de LightGBM es m−7 a m−2 inclusive: seis meses maduros. En julio 2020, diciembre 2019–mayo 2020. El target de julio se evaluará al ingresar septiembre. Las filas son observaciones cliente-mes.

## Optimización de hiperparámetros

HPO histórica: dos folds temporales (entrenamiento enero–marzo, validación mayo; entrenamiento enero–abril, validación junio). 40 trials y cinco semillas por trial; objetivo de ganancia suavizada combinando los folds; suavizado por cantidad de contactos (1,5 % de la cartera) y por iteración de boosting (25). Se seleccionó también según costo computacional. `config/hpo` contiene los resultados originales y los archivos `elegido.json` exactos. Los hiperparámetros están disponibles en agosto 2019 y permanecen fijos. V5 reutiliza los de v3.

| Parámetro | v3 / v5 | v4 |
|---|---:|---:|
| Learning rate | 0,020357 | 0,026235 |
| Num leaves | 247 | 309 |
| Min data fraction | 0,0018275 | 0,00413665 |
| Feature fraction | 0,614761 | 0,766427 |
| Bagging fraction | 0,785088 | 0,630482 |
| Árboles | 378 | 341 |
| Peso de BAJA+1 como positiva | 0,50 | 0,25 |

Los valores exactos prevalecen en los JSON. LightGBM usa BAJA+2 como positiva con peso 1, CONTINUA como negativa con peso 1, y BAJA+1 positiva con peso reducido. Los scores base no se interpretan directamente como probabilidades de BAJA+2.

## Calidad y construcción de variables

Se fijan esquema y orden de variables en la ingesta. El detector identifica constancia, saltos en proporciones de NA/ceros, recodificaciones, escalas y drift en relación con la historia disponible. El diagnóstico distingue roturas confirmadas, probables y drift; confirmada significa según las reglas del detector, no confirmación externa. Los tratamientos incluyen anulación y reescalado cuando corresponde. Se preserva la información de diagnóstico antes del tratamiento. El reporte muestra NA y ceros por variable y su referencia histórica, no agregados globales.

- v3: variables bancarias originales, rezagos 1–2 y diferencias.
- v4: las variables monetarias se expresan como percentiles dentro del mes (ceros y NA se conservan), con rezagos y diferencias.
- v5: incorpora estadísticas longitudinales de seis meses sobre las variables seleccionadas en `config/longitudinal.toml`.

Se usan tres semillas (200003, 201003, 202003) por modelo y seis hilos. Los árboles se reajustan cada mes; las tres predicciones por modelo se promedian. No se reoptimiza HPO en 2020.

## Reconstrucción histórica y stacking

Los scores de agosto–diciembre 2019 se reconstruyen usando la configuración definitiva; cada mes utiliza únicamente las etiquetas maduras de su ventana. No se emiten recomendaciones históricas. Se guardan con procedencia `replay`. Los scores de desarrollo de HPO no se admiten como entrenamiento del stacking. La regresión logística usa logits estandarizados de los scores (media y desviación del conjunto de ajuste), regularización L2 y target BAJA+2. Usa entre tres y seis meses maduros; en enero 2020 dispone de agosto–noviembre 2019, en julio de diciembre 2019–mayo 2020.

| Variante | Predictores | Peso de meses anómalos |
|---|---|---|
| Contemporáneo adaptativo (principal) | Scores del mes | Completo |
| Contemporáneo robusto | Scores del mes | 0,25 |
| Temporal adaptativo | Scores actuales y rezagados 1–2, indicadores de faltantes | Completo |
| Temporal robusto | Igual al temporal | 0,25 |

El detector de prevalencia compara el último target maduro con la mediana de hasta seis meses previos (mínimo tres); ratio inferior a 0,5 o superior a 2 se señala como anomalía. La ponderación robusta reduce el peso de dichos meses, pero la variante principal conserva el peso completo. Las alternativas se calculan y evalúan sin intervenir en las recomendaciones oficiales. Las referencias históricas por fracción de contactos son auxiliares o respaldo si el stacking no está activo.

## Decisión económica y evaluación

Beneficio neto por acierto = $1.072.500; costo por contacto erróneo = $27.500. Ganancia esperada = 1.100.000 × p − 27.500, por lo que se contacta si p ≥ 0,025. No hay tope obligatorio de contactos en la política principal. La ganancia observada es 1.100.000 × aciertos − 27.500 × contactos, una vez conocidas las etiquetas. El máximo retrospectivo es el máximo de esa ganancia para todos los cortes posibles del ranking fijo; no se usa como decisión operativa. AUC mide discriminación, precisión y recall miden selección, lift compara con selección aleatoria. La probabilidad del stacking es una estimación de riesgo cuya calibración debe evaluarse empíricamente.

## Reproducibilidad y límites

Se conserva la configuración del manifiesto y los hiperparámetros seleccionados. La migración solo cambia ubicación y mantiene la identidad lógica de la caché; las predicciones congeladas no se recalculan. El diseño de la reconstrucción histórica se eligió tras una caminata inicial de 2020: los resultados de enero–junio de la segunda caminata son exploratorios en cuanto a selección de estrategia, aunque cada ajuste respeta el orden temporal. Julio–septiembre permanecían sin observar al preparar esta distribución. El límite de 15 minutos por ciclo requiere comprobación integral en la máquina de evaluación. La inicialización desde cero y la migración con los datos reales se deben validar localmente.
