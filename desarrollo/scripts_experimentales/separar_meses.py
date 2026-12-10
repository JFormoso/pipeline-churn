
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pyarrow.csv as csv

# Rutas recibidas desde la terminal
archivo_parquet = Path(sys.argv[1])
carpeta_salida = Path(sys.argv[2])

carpeta_salida.mkdir(parents=True, exist_ok=True)

# Abrir el Parquet sin cargarlo completamente en RAM
dataset = ds.dataset(archivo_parquet, format="parquet")

col_id = "numero_de_cliente"
col_mes = "foto_mes"

# Verificar columnas obligatorias
for columna in [col_id, col_mes]:
    if columna not in dataset.schema.names:
        raise ValueError(f"Falta la columna {columna}")

# Conservar todas las columnas excepto el target original
columnas = [
    c for c in dataset.schema.names
    if c != "clase_ternaria"
]

# Detectar si foto_mes está almacenado como texto
tipo_mes = dataset.schema.field(col_mes).type

mes_como_texto = (
    pa.types.is_string(tipo_mes)
    or pa.types.is_large_string(tipo_mes)
)

# Procesar enero a junio de 2020
meses = [202000 + m for m in range(1, 7)]

for mes in meses:

    destino = carpeta_salida / f"{mes}.csv"

    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}")

    valor_mes = str(mes) if mes_como_texto else mes

    # Leer solamente las filas del mes correspondiente
    tabla = dataset.to_table(
        filter=ds.field(col_mes) == valor_mes,
        columns=columnas
    )

    n_filas = tabla.num_rows

    if n_filas == 0:
        raise ValueError(f"No se encontraron datos para {mes}")

    # Validar identificadores
    ids = tabla[col_id]

    if ids.null_count > 0:
        raise ValueError(f"Hay IDs nulos en {mes}")

    n_clientes = pc.count_distinct(ids).as_py()

    if n_clientes != n_filas:
        raise ValueError(f"Hay IDs duplicados en {mes}")

    # Exportar a CSV
    csv.write_csv(tabla, destino)

    peso_mb = destino.stat().st_size / 1024**2

    print(
        f"{mes}: {n_filas:,} filas | "
        f"{n_clientes:,} clientes | "
        f"{peso_mb:.1f} MB",
        flush=True
    )

    # Liberar la tabla antes de procesar el siguiente mes
    del tabla, ids

print("\nExportación finalizada correctamente.")
