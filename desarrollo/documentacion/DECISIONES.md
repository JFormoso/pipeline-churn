# Decisiones de churn-pipeline-v4

Versión final: solo las decisiones adoptadas. Todo valor numérico está en `config/config.toml`.

## Datos y modelos (definidos con 2019)

| Tema | Decisión |
| --- | --- |
| Target | BAJA+1 / BAJA+2 / CONTINUA por presencia; el target de j se conoce en j+2 y antes nunca es negativo |
| Ingesta | Esquema fijado en el primer mes; columnas faltantes = NA, nuevas se ignoran, `clase_ternaria` se descarta |
| Roturas | Detector con señales poblacionales e intra-cliente y referencia expansiva; tres niveles (confirmada, probable, drift); confirmada → la variable se anula ese mes (o se reescala con evidencia estricta); variables de fecha relativa solo se confirman con reglas absolutas; diagnóstico congelado por mes |
| Features | v3: variables tratadas + lags y deltas a 1 y 2 meses calendario. Una variable anulada por rotura toma, por cliente, el último valor válido (hasta 2 meses atrás), tanto en el propio mes como cuando ese mes es rezago de los siguientes; si no hay valor válido queda NA. Así NA significa solo "no había dato" y un mes roto no cambia la escala de los scores. v4: igual, con percentil dentro del mes de las variables de monto. Lista de descarte por estabilidad con información hasta 201908 |
| Ventana | 6 meses calendario m-7..m-2; un mes faltante se informa y no se reemplaza |
| Hiperparámetros | Una búsqueda con la información disponible en 201908: folds 201901-03 → 201905 y 201901-04 → 201906, 5 semillas por trial. Etapa 1: opción de BAJA+1; etapa 2: 40 trials de Optuna; entre las configuraciones a menos de 2 M por fold de la mejor, la más rápida |
| Resultado de la búsqueda | v3: BAJA+1 positivo con peso 0,5, trial 21, 378 árboles. v4: BAJA+1 positivo con peso 0,25, trial 24, 341 árboles. Fijos en toda la caminata |

## Ciclo mensual

| Tema | Decisión |
| --- | --- |
| Modelos base | v3 y v4 se reentrenan cada mes con la ventana y la configuración fija; 2 semillas por modelo |
| Scores | Se guardan una vez por modelo y mes con su procedencia; nunca se recalculan hacia atrás |
| Stacking | Regresión logística sobre los logits de v3 y v4 en j, j-1 y j-2; rezago faltante = logit actual + indicador; objetivo BAJA+2; últimos 6 meses maduros con scores, mínimo 3; L2 = 1e-4 x filas |
| Envío | Con el stacking activo, se envía a quien tenga probabilidad de BAJA+2 >= 2,5 % (equilibrio: 27.500 / 1.100.000) |
| Tope de envíos | La cantidad del umbral se compara con la de referencia (la fracción del respaldo, que solo depende del orden). Fuera de 0,5–1,5 veces la referencia, se envía la referencia ordenando por el stacking. Motivo: la escala del stacking se mueve si el archivo del mes viene corrido (v3 en 202007 enviaba 1.225). Banda declarada a priori, sin mirar resultados |
| Tablero | Uno por mes (`output/tableros/dashboard_<mes>.html`), con lo que se sabía al procesar ese mes |
| Respaldo | Mientras el stacking no está activo: promedio de v3 y v4, enviando la fracción que maximiza la ganancia de los últimos 3 meses maduros |
| Arranque | La caminata empieza en 201908 para acumular scores: el stacking se activa en 201912 y todo 2020 se decide con él |
| Ganancia | +1.072.500 por BAJA+2 contactado (neto), -27.500 por cualquier otro contacto |
| Reporte | Por mes, cuando madura su target: estrategia usada, envíos, aciertos, ganancia y máxima ganancia posible |
