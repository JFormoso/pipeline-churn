#!/bin/bash
# Ejecutar desde la raíz de churn-pipeline-v4. No mueve ni borra datos.
set -euo pipefail
repo="$(pwd -P)"
base="$(dirname "$repo")"
raiz="$base/experimentos/09_caminata_hist_3sem_h6"
alias_dir="$base/churn-entrega"
fallar() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ -f "$repo/pyproject.toml" && -f "$repo/dashboard_caminata_v3.py" && -d "$repo/src/churn4" ]] || fallar 'Ejecutar desde churn-pipeline-v4 (con dashboard v3 instalado).'
[[ -f "$repo/config/caminata_hist_3sem_h6.toml" && -f "$raiz/estado/integracion_config.json" && -d "$raiz/input" && -d "$raiz/output" ]] || fallar 'No se encuentra la caminata definitiva.'
for mes in 202001 202002 202003 202004 202005 202006; do
  [[ -f "$raiz/estado/logs/ciclo_$mes.json" && -f "$raiz/output/churn_$mes.csv" ]] || fallar "Falta el ciclo o la entrega de $mes. No se modifica nada."
done
if [[ -e "$alias_dir" || -L "$alias_dir" ]]; then
  [[ -L "$alias_dir" && "$alias_dir" -ef "$raiz" ]] || fallar 'churn-entrega ya existe y apunta a otra ubicación.'
fi
# Preparar archivos en temporales y no sobrescribir archivos preexistentes distintos.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/ejecutar" <<'RUN'
#!/bin/bash
set -euo pipefail
raiz="$(cd -P -- "$(dirname "$0")" && pwd -P)"
repo="$(cd -P -- "$raiz/../../churn-pipeline-v4" && pwd -P)"
script="$repo/dashboard_caminata_v3.py"
config="$repo/config/caminata_hist_3sem_h6.toml"
usage() { printf 'Uso: ./ejecutar 202007|202008|202009\n     ./ejecutar --dashboard  (sin entrenar)\n'; }
[[ $# -eq 1 ]] || { usage; exit 2; }
[[ -f "$script" && -f "$config" && -f "$raiz/estado/integracion_config.json" ]] || { echo 'Falta código, configuración o estado.' >&2; exit 1; }
cd "$repo"
case "$1" in
  --dashboard)
    exec uv run python "$script" --raiz "$raiz" --config "$config"
    ;;
  202007|202008|202009)
    [[ -f "$raiz/input/$1.csv" ]] || { echo "Falta input/$1.csv. Copiá el archivo allí antes de ejecutar." >&2; exit 1; }
    [[ ! -e "$raiz/estado/logs/ciclo_$1.json" ]] || { echo "El mes $1 ya fue procesado. Para regenerar el reporte: ./ejecutar --dashboard" >&2; exit 1; }
    # El script v3 verifica orden, configuración congelada y ausencia de archivos futuros.
    exec /usr/bin/time -p caffeinate -i uv run python "$script" --raiz "$raiz" --config "$config" --datos "$raiz/input" --mes "$1"
    ;;
  *) usage; exit 2 ;;
esac
RUN
cat > "$tmp/README_ENTREGA.md" <<'MD'
# Pipeline mensual de churn — entrega

Esta carpeta es el entorno operativo de la caminata definitiva `09_caminata_hist_3sem_h6`. El acceso `churn-entrega` apunta a esa misma carpeta, no a una copia. El código permanece en `../../churn-pipeline-v4` (ruta relativa a la ubicación física del experimento).

## Uso en la Mac

1. Copiar únicamente el CSV del mes recibido a `input/`, con nombre `YYYYMM.csv`, separador coma y encabezado, sin target. No agregar meses futuros por adelantado.
2. Abrir Terminal en `~/Documents/pipelines-v200/churn-entrega`.
3. Ejecutar `./ejecutar 202007` (julio), `./ejecutar 202008` (agosto) o `./ejecutar 202009` (septiembre), en ese orden.
4. Consultar `output/churn_YYYYMM.csv` y `output/dashboard_caminata.html`.

El comando mide el tiempo integral de ejecución (`real`, en segundos), incluido el dashboard, pero no la copia del CSV anterior al comando. El límite de la consigna incluye ambos. No reejecutar un mes terminado. Si únicamente falta actualizar el HTML, ejecutar `./ejecutar --dashboard`; no entrena.

## Estructura

- `input/`: archivos mensuales de entrada.
- `output/`: CSV de entrega (`numero_de_cliente`, `probabilidad`, `enviar`) y dashboard acumulativo. `output/tableros/` conserva los informes internos.
- `estado/`: etiquetas maduras, datos procesados, features, hiperparámetros, scores, decisiones y diagnósticos necesarios para continuar. No borrar ni editar.
- `ejecutar`: interfaz operativa; llama al script de dashboard v3 y al pipeline existente.

## Stack tecnológico y metodología

Python, uv, pandas, NumPy, PyArrow/Parquet, LightGBM, Optuna (optimización histórica), HTML/CSS/SVG, Git y pytest. La orquestación se realiza con scripts de Python y una envoltura Bash para la ejecución manual en macOS.

Tres variantes LightGBM (v3, v4, v5), tres semillas por variante, seis hilos y una ventana de seis meses con etiquetas maduras. Los hiperparámetros permanecen fijos. El stacking contemporáneo adaptativo combina los scores para estimar BAJA+2; las variantes alternativas se monitorean sin generar recomendaciones oficiales adicionales. La política principal usa un umbral económico del 2,5 %. El target de cada mes madura dos meses después. Los resultados pendientes no se interpretan como cero.

Los scores históricos de agosto a diciembre de 2019 se reconstruyeron con la configuración definitiva. La decisión de inicializar el stacking de esta manera se tomó después de una primera caminata de 2020; por ello, esa comparación es retrospectiva y debe explicitarse ante la consigna que restringe la definición de estrategias a 2019. El reentrenamiento mensual usa únicamente información disponible en cada ciclo.

Esta carpeta es una interfaz local, no una distribución autónoma. Para trasladarla a otra computadora se requiere también el código, el entorno, el estado completo y las entradas históricas correspondientes. No publicar los datos bancarios, identificadores ni scores en Git.
MD
for archivo in ejecutar README_ENTREGA.md; do
  if [[ -e "$raiz/$archivo" || -L "$raiz/$archivo" ]]; then
    [[ -f "$raiz/$archivo" && ! -L "$raiz/$archivo" ]] && cmp -s "$tmp/$archivo" "$raiz/$archivo" || fallar "Ya existe $archivo con otro contenido; no se sobrescribe."
  fi
done
for archivo in ejecutar README_ENTREGA.md; do
  if [[ ! -e "$raiz/$archivo" ]]; then
    cp -p "$tmp/$archivo" "$raiz/$archivo"
  fi
done
chmod u+x "$raiz/ejecutar"
if [[ ! -L "$alias_dir" ]]; then
  ln -s 'experimentos/09_caminata_hist_3sem_h6' "$alias_dir"
fi
printf '\nEntrega preparada: %s\n' "$alias_dir"
printf 'Para comprobar sin entrenar:\n  cd "%s"\n  ./ejecutar --dashboard\n' "$alias_dir"
