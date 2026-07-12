# Baseline Fase 0

Fecha: 2026-07-10
Rama base: Interfaz
Rama de trabajo: fase-0-residuo-multiclase

## Alcance

Esta fase solo corrige la definicion de residuo visual usada por `evaluate.py`
para modelos multiclase. No modifica checkpoints, pesos, arquitectura de
inferencia ni la interfaz Streamlit.

## Funcionamiento actual verificado

- La aplicacion Streamlit responde en `http://127.0.0.1:8501`.
- El checkpoint operativo predeterminado es `checkpoints/best_model.pth`.
- El modelo v2 reconoce cinco clases: `fondo`, `arroz`, `papa`, `pollo`,
  `salsa`.
- El registro actual `data/registro_predicciones.csv` contiene columnas
  antiguas compatibles: `fecha_hora`, `modelo`, `fondo`, `arroz`, `papa`,
  `pollo`, `salsa`, `total_comida_pct`.

## Definicion operacional de residuo visual

El residuo visual total es la suma de pixeles pertenecientes a las clases de
alimento configuradas en `config.FOOD_CLASSES`.

Para v2:

- `arroz`
- `papa`
- `pollo`
- `salsa`

Denominador: todos los pixeles de la mascara evaluada, redimensionada a
`256x256`. Esta metrica no representa gramos, kilogramos ni volumen real.

Si en fases futuras se usa una region de interes de bandeja o plato, esa ROI
debera aplicarse antes de calcular el porcentaje.

## Riesgos pendientes fuera de esta fase

- El CSV actual no incluye menu, turno, fuente, observaciones ni imagen
  asociada.
- El flujo operativo todavia vive principalmente en `app/main.py`.
- No se implementa dashboard, Plotly, SQLite ni recomendaciones en esta fase.
