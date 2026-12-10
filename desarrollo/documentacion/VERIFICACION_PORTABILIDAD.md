# Verificación de la reorganización

- Configuración definitiva y HPO original: cotejados con el manifiesto real del experimento `09_caminata_hist_3sem_h6`; coincidencia exacta.
- 115 pruebas aprobadas en la suite con almacenamiento Parquet sustituido por pickle exclusivamente en el entorno de prueba (PyArrow no estaba instalado en el entorno de preparación). Después se añadió una prueba adicional de migración; las tres pruebas de `test_portabilidad.py` pasaron, incluida esta última. Los archivos de prueba no se incluyen en el proyecto.
- Prueba de identidad de caché: se entrenó v5 con datos sintéticos, se copió el estado a otro directorio y se verificó la reutilización sin cambiar la metadata del score.
- Prueba de migración: copia de artefactos simulados, materialización de enlaces, conservación de la fuente y rechazo de un destino ocupado.
- Prueba de inicialización: desde enero de 2019 a marzo de 2020, con datos sintéticos, árboles reducidos y el sustituto de Parquet; se comprobó stacking activo desde enero y generación de las entregas y del dashboard.
- Verificación de Git: los CSV de entrada/salida y Parquet de estado simulados fueron ignorados; se mantuvieron solo los `.gitkeep` de los directorios privados.

Pendiente: instalar las versiones del lockfile en la Mac, ejecutar la suite con PyArrow real, migrar el estado real, regenerar el dashboard y probar un nuevo mes en una copia aislada. El presupuesto de 15 minutos aún requiere una medición integral. Los resultados de las pruebas sintéticas no son métricas de rendimiento predictivo ni económico.
