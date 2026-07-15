# Changelog

Todos los cambios notables del proyecto se documentan aquí.  
Formato basado en [Keep a Changelog](https://keepachangelog.com/es/1.1.0/).

---

## [2.3.0] — 2026-07-15

### Añadido
- **Pruebas unitarias (`tests/`)**: Implementación de pruebas automatizadas para la validación del esquema CSV, cálculo de estadísticas del dashboard y definición de residuos.
- **Modelo de prueba (`test_model/`)**: Inclusión de un modelo con pesos reducidos para la ejecución rápida de tests (`ecomeal_unet_model.pt`).
- **Nuevos módulos en `app/`**:
  - `data/`: Gestión centralizada de esquemas de datos (`schema.py`), repositorios para acceso a datos (`repository.py`) y scripts de migración (`migrations.py`).
  - `stats/`: Separación y encapsulamiento de la lógica de negocio para estadísticas descriptivas y análisis histórico.
  - `views/`: Modularización de la interfaz de usuario de Streamlit en vistas independientes (`dashboard.py`, `history.py`, `new_analysis.py`).

### Modificado
- Refactorización de la aplicación principal para utilizar los nuevos submódulos (`views`, `stats`, `data`), mejorando significativamente la escalabilidad y mantenibilidad del código frontend.

---

## [2.2.0] — 2026-07-10

### Añadido
- **Detección con Cámara Local (OpenCV)**: Se incorporó soporte para conectar la cámara de la computadora a la interfaz de Streamlit, permitiendo la inferencia en vivo (segmentación de cada frame en tiempo real) y la captura manual.
- **Modo de Captura Automática**: Nuevo modo inteligente que detecta la presencia de una charola rectangular metálica (mediante filtrado de color HSV y detección de contornos). El sistema evalúa la quietud de la charola a través de una diferencia de frames (estabilidad de movimiento) y captura automáticamente la imagen cuando está completamente posicionada e inmóvil.
- **Registro Histórico de Predicciones**: Cada vez que se captura automáticamente la charola, los resultados de la inferencia (porcentajes de cada alimento y el desperdicio total) se guardan persistentemente en un nuevo archivo `data/registro_predicciones.csv` junto con la fecha y el modelo utilizado.
- **Pestaña de Historial en Streamlit**: Añadida una nueva sección `"📋 Historial de Capturas"` en la interfaz web para visualizar el CSV de registros, aplicar filtros por rango de fechas, ver el promedio de desperdicio y descargar el reporte completo.
- **Calibración en tiempo real**: Controles deslizantes añadidos a la barra lateral (sidebar) para ajustar los umbrales del detector automático (Sensibilidad de movimiento, área mínima, color HSV) directamente desde la aplicación.

---

## [2.1.0] — 2026-07-03

### Añadido
- **Arquitectura Multi-Modelo y Multi-Clase**: La aplicación Streamlit y los scripts de inferencia ahora soportan cargar modelos con arquitecturas de clases completamente diferentes sin requerir cambios en el código.
- **Metadatos auto-generados (`.json`)**: El script `train.py` ahora genera un archivo `.json` de metadatos (clases, colores, rutas de logs) de forma automática junto con cada checkpoint (`.pth`). Se crearon retrospectivamente los JSON para los modelos de las versiones 1.0.0 y 2.0.0.
- **Organización por carpetas versionadas**: Añadida la variable `MODEL_VERSION` al `.env` para organizar automáticamente los checkpoints, logs y resultados generados por cada entrenamiento en subdirectorios aislados (ej. `checkpoints/v3_experimento/`).

### Modificado
- **`app/inference.py`**: Refactorización completa. Implementado el descubrimiento recursivo de checkpoints y la carga dinámica de metadatos.
- **`app/main.py`**: Toda la interfaz web es ahora dinámica. La leyenda, las tarjetas de métricas, y las pestañas de gráficas evolucionan y se adaptan al archivo de metadatos asociado al modelo seleccionado.
- **`src/utils.py`**: Actualizado `save_checkpoint` para automatizar la generación de los archivos JSON.

## [2.0.0] — 2026-07-02

### Añadido
- **Modelos entrenados versionados**: Los pesos `best_model.pth` y `last_model.pth` (v2) ahora están incluidos en el repositorio para facilitar la reproducibilidad.
- **Resultados completos versionados**: Visualizaciones de predicción por época (`results/pred_epoch*_val.png`) y curvas de entrenamiento (`results/training_curves.png`) incluidas en el repositorio.
- **Archivo `.env.example`**: Plantilla de variables de entorno para gestionar credenciales de Roboflow de forma segura.
- **`python-dotenv`** añadido a `requirements.txt` para carga automática de `.env`.
- **`CHANGELOG.md`**: Este archivo de historial de cambios.
- **`CONTRIBUTING.md`**: Guía de contribución al proyecto.

### Modificado
- **`config.py`**: Las credenciales de Roboflow (`ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT`, `ROBOFLOW_VERSION`) se leen ahora desde variables de entorno en lugar de estar codificadas directamente. **Las claves hardcodeadas han sido eliminadas del código fuente.**
- **`roboflow_download.py`**: Validación actualizada para detectar credenciales vacías (flujo `.env`) en lugar del patrón `TU_`.
- **`README.md`**: Refactorización completa con estándares GitHub: badges, diagrama de arquitectura, sección de modelos entrenados, guía de credenciales seguras, tabla de resultados actualizada, y estructura del repositorio revisada.
- **`requirements.txt`**: Dependencias reorganizadas por categoría y `python-dotenv` añadido.

### Seguridad
- La API Key de Roboflow ya no aparece en ningún archivo del repositorio. Fue movida a variables de entorno (`.env`, ignorado por `.gitignore`).

---

## [1.0.0] — 2026-07-01

### Añadido
- Arquitectura *Smaller U-Net* con encoder MobileNetV2 preentrenado en ImageNet.
- 5 clases de segmentación: `fondo`, `arroz`, `papa`, `pollo`, `salsa`.
- Pipeline completo: descarga Roboflow → entrenamiento → evaluación → app Streamlit.
- Métricas implementadas: Pixel Accuracy, mIoU, Dice Score, DPA.
- Aplicación web Streamlit con 4 pestañas de visualización.
- Log de entrenamiento CSV por época (`logs/training_log_v1.csv`).
- Visualizaciones de predicción cada 5 épocas durante el entrenamiento.
- Primeros modelos entrenados: `best_model_v1.pth`, `last_model_v1.pth`.
