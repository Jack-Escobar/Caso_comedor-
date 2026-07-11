# Persistencia CSV Extendida - Fase 1

## Objetivo

Separar la lectura, validacion, normalizacion, migracion y escritura del
registro de predicciones de la interfaz Streamlit.

Esta fase mantiene CSV como persistencia inicial. No incorpora SQLite, Plotly,
dashboard ni cambios al modelo.

## Esquema anterior

El archivo `data/registro_predicciones.csv` usaba:

- `fecha_hora`
- `modelo`
- `fondo`
- `arroz`
- `papa`
- `pollo`
- `salsa`
- `total_comida_pct`

## Esquema extendido

El esquema nuevo usa siempre este orden de columnas:

- `id`
- `fecha_hora`
- `menu`
- `turno`
- `fuente_imagen`
- `imagen_id`
- `checkpoint`
- `modelo_version`
- `fondo_pct`
- `arroz_pct`
- `papa_pct`
- `pollo_pct`
- `salsa_pct`
- `clase_predominante`
- `residuo_visual_total_pct`
- `calidad_captura`
- `observaciones`
- `created_at`

## Migracion segura

La migracion se realiza mediante `app.data.migrations.safe_migrate_csv`.

Estrategia:

1. Leer el archivo actual si existe.
2. Si no existe o esta vacio, crear un CSV vacio con encabezados extendidos.
3. Si ya tiene el esquema extendido exacto, no modificarlo.
4. Si tiene esquema antiguo, crear respaldo controlado en
   `registro_predicciones.csv.fase1.bak`.
5. Validar que el respaldo pueda leerse.
6. Convertir filas antiguas al esquema nuevo.
7. Escribir primero en un archivo temporal.
8. Validar encabezados y filas temporales.
9. Reemplazar el original solo si la validacion fue correcta.

La migracion es idempotente: una segunda ejecucion no duplica filas ni regenera
identificadores.

## Identificadores

Los registros nuevos usan UUID.

Los registros heredados usan un ID estable con prefijo `legacy-`, calculado con
SHA-256 a partir del numero de fila original y los valores del esquema antiguo.
Esto evita que una segunda migracion genere IDs diferentes.

## Valores neutrales para registros antiguos

- `menu`: `No registrado`
- `turno`: `No registrado`
- `fuente_imagen`: `legacy`
- `imagen_id`: vacio
- `checkpoint`: vacio, porque el CSV antiguo guardaba nombre de modelo, no
  archivo de checkpoint
- `modelo_version`: valor de la columna antigua `modelo`
- `calidad_captura`: vacio
- `observaciones`: `Registro migrado desde esquema anterior`
- `created_at`: vacio

## Denominador y escala

Los porcentajes se guardan en escala `0-100`.

El denominador actual de `residuo_visual_total_pct` es la mascara completa
evaluada, redimensionada a `256x256`. No representa gramos, kilogramos ni
volumen real.

En fases futuras, si se introduce una region de interes de bandeja o plato,
esa decision debe documentarse antes de comparar nuevos datos con datos
anteriores.

## Clase predominante

`clase_predominante` se calcula solo entre:

- `arroz`
- `papa`
- `pollo`
- `salsa`

`fondo` no participa. Si todas las clases de alimento son cero, se usa
`sin_residuo_detectado`.

## Limitaciones actuales

- Los cuatro registros heredados no contienen menu ni turno real.
- El checkpoint antiguo no puede determinarse con certeza desde el CSV.
- No se guardan imagen original, mascara ni overlay por defecto.
- El archivo `CHANGELOG.md` conserva deuda de codificacion; no se modifica en
  esta fase para evitar cambios riesgosos.
