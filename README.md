# 🍽️ Estimación de Desperdicio Alimentario — Comedor UNCP

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/Licencia-MIT-green)

**Segmentación semántica de charolas de comedor universitario para cuantificar el desperdicio alimentario.**  
Arquitectura: *Smaller U-Net* + encoder *MobileNetV2* preentrenado en ImageNet.

</div>

---

## 📋 Tabla de Contenidos

- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Requisitos](#-requisitos)
- [Instalación](#-instalación)
- [Configuración](#-configuración)
- [Flujo de Trabajo](#-flujo-de-trabajo)
  - [1. Descarga del Dataset](#1-descarga-del-dataset)
  - [2. Entrenamiento](#2-entrenamiento)
  - [3. Evaluación](#3-evaluación)
  - [4. Aplicación Web](#4-aplicación-web)
- [Clases de Segmentación](#-clases-de-segmentación)
- [Métricas](#-métricas)
- [Resultados](#-resultados)

---

## 🎯 Descripción del Proyecto

Este proyecto implementa un sistema de visión computacional para estimar el **porcentaje de desperdicio alimentario** en el comedor universitario de la UNCP. El modelo recibe fotografías de charolas y produce una máscara de segmentación semántica que identifica:

- Las regiones ocupadas por **comida** (desperdicio potencial)
- El **plato** y la **charola** de referencia
- El **vaso**

Con estas máscaras se puede calcular qué porcentaje del área del plato está ocupado por comida, estimando así el nivel de desperdicio.

---

## 📁 Estructura del Proyecto

```
Caso_comedor_U/
│
├── config.py                   # ⚙️  Configuración global (rutas, hiperparámetros, clases)
├── train.py                    # 🏋️  Script principal de entrenamiento
├── evaluate.py                 # 📊  Evaluación final sobre el conjunto test
├── roboflow_download.py        # ⬇️  Descarga y conversión del dataset desde Roboflow
│
├── src/                        # 📦  Módulos del núcleo ML (importables como paquete)
│   ├── __init__.py
│   ├── model.py                #     Arquitectura U-Net + CombinedLoss
│   ├── dataset.py              #     Dataset PyTorch + transformaciones Albumentations
│   ├── utils.py                #     Checkpoints, logging CSV, visualizaciones
│   └── metrics.py              #     Pixel Accuracy, IoU, Dice, DPA
│
├── app/                        # 🌐  Aplicación web Streamlit para prueba e inspección
│   ├── main.py                 #     Interfaz principal (4 pestañas)
│   └── inference.py            #     Carga del modelo y pipeline de inferencia
│
├── docs/                       # 📚  Documentación adicional
│   └── analisis_viabilidad.md  #     Análisis de viabilidad del proyecto
│
├── dataset/                    # 🗂️  Dataset (generado por roboflow_download.py — no en git)
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   ├── val/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       ├── images/
│       └── masks/
│
├── checkpoints/                # 💾  Pesos del modelo (no en git)
│   ├── best_model.pth
│   └── last_model.pth
│
├── logs/                       # 📈  CSV de métricas por época (no en git)
│   └── training_log.csv
│
├── results/                    # 🖼️  Visualizaciones y reportes generados (no en git)
│   ├── training_curves.png
│   ├── pred_epoch*_val.png
│   └── test_results.json
│
├── requirements.txt            # 📌  Dependencias Python
└── .gitignore
```

---

## ⚙️ Requisitos

- Python 3.10+
- GPU con CUDA 12.x recomendado (RTX 3060 6GB o superior)
- Cuenta en [Roboflow](https://roboflow.com) con el proyecto anotado

### Dependencias principales

| Librería | Versión |
|---|---|
| torch + torchvision | ≥ 2.1.0 (CUDA 12.1) |
| segmentation-models-pytorch | ≥ 0.3.3 |
| albumentations | ≥ 1.3.1 |
| streamlit | ≥ 1.35.0 |
| opencv-python | ≥ 4.8.0 |
| pandas | ≥ 2.0.0 |

---

## 🚀 Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/<tu-usuario>/Caso_comedor_U.git
cd Caso_comedor_U
```

### 2. Crear y activar un entorno virtual

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Instalar PyTorch con soporte CUDA

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Instalar el resto de dependencias

```bash
pip install -r requirements.txt
```

---

## 🔧 Configuración

Edita el archivo [`config.py`](config.py) antes de comenzar. Los campos más importantes:

```python
# Clases de segmentación
NUM_CLASSES = 4
CLASS_NAMES = ["charola", "comida", "plato", "vaso"]

# Tamaño de entrada del modelo
IMAGE_HEIGHT = 256
IMAGE_WIDTH  = 256

# Hiperparámetros de entrenamiento
BATCH_SIZE   = 16
NUM_EPOCHS   = 50
LEARNING_RATE = 1e-4

# Credenciales de Roboflow (requerido para descarga del dataset)
ROBOFLOW_API_KEY   = "TU_API_KEY"    # ← Reemplazar con tu clave
ROBOFLOW_WORKSPACE = "tu-workspace"
ROBOFLOW_PROJECT   = "tu-proyecto"
ROBOFLOW_VERSION   = 1
```

> ⚠️ **Seguridad**: Nunca subas tu API Key a GitHub. Considera usar variables de entorno:
> ```bash
> # .env (añadido al .gitignore)
> ROBOFLOW_API_KEY=tu_clave_secreta
> ```

---

## 🔄 Flujo de Trabajo

### 1. Descarga del Dataset

Asegúrate de tener tu proyecto anotado en Roboflow con las 4 clases, luego ejecuta:

```bash
python roboflow_download.py
```

Esto descargará el dataset en formato COCO, convertirá las anotaciones a máscaras PNG y organizará todo en `dataset/train/`, `dataset/val/` y `dataset/test/`.

---

### 2. Entrenamiento

```bash
# Entrenamiento estándar
python train.py

# Reanudar desde el último checkpoint
python train.py --resume

# Verificar que el modelo converge (overfit de un batch)
python train.py --overfit_test
```

Durante el entrenamiento se generan automáticamente:
- `checkpoints/best_model.pth` — mejor modelo por mIoU de validación
- `checkpoints/last_model.pth` — estado del último epoch
- `logs/training_log.csv` — métricas por época
- `results/pred_epoch*_val.png` — visualizaciones cada 5 épocas

---

### 3. Evaluación

```bash
# Evaluar con el mejor modelo
python evaluate.py

# Evaluar con un checkpoint específico
python evaluate.py --checkpoint last_model.pth
```

Genera `results/test_results.json` con todas las métricas del conjunto test.

---

### 4. Aplicación Web

```bash
python -m streamlit run app/main.py
```

Abre `http://localhost:8501` en tu navegador. La app incluye:

| Pestaña | Descripción |
|---------|-------------|
| 🔍 **Probar Modelo** | Sube una imagen y obtén la máscara predicha + **% de comida en el plato** |
| 📈 **Curvas de Entrenamiento** | Gráfica de loss, mIoU, Dice, DPA y tabla del log CSV |
| 🎞️ **Evolución por Época** | Slider para ver las predicciones guardadas durante el entrenamiento |
| 📊 **Métricas Detalladas** | Gráficas interactivas seleccionables y estadísticas por fase |

Desde el **sidebar** puedes cambiar entre `best_model.pth` y `last_model.pth` en tiempo real.

---

## 🏷️ Clases de Segmentación

| Índice | Nombre | Color | Descripción |
|--------|--------|-------|-------------|
| 0 | `charola` | ⬛ Gris oscuro | Charola, cubiertos, bandeja |
| 1 | `comida` | 🟠 Naranja | Restos de comida (desperdicio) |
| 2 | `plato` | 🔵 Azul claro | Plato o recipiente |
| 3 | `vaso` | 🟢 Verde claro | Vaso o recipiente de bebida |

---

## 📊 Métricas

El proyecto implementa 4 métricas de evaluación para segmentación semántica:

| Métrica | Descripción |
|---------|-------------|
| **Pixel Accuracy (PA)** | Porcentaje global de píxeles clasificados correctamente |
| **mIoU** | Intersection over Union promedio sobre todas las clases |
| **Dice Score** | Coeficiente de similitud de Sørensen-Dice (útil con desbalance de clases) |
| **DPA** | Distribución de Precisión de Área — mide si el modelo estima correctamente el % de área por clase |

El **DPA de la clase `comida`** es la métrica más relevante para el objetivo del proyecto, ya que indica qué tan bien el modelo predice la fracción del área ocupada por alimentos.

---

## 📈 Resultados

Resultados del entrenamiento completado (50 épocas, encoder MobileNetV2):

| Métrica | Train (ép. 50) | Val (ép. 50) |
|---------|:--------------:|:------------:|
| Loss | 0.6789 | 0.7206 |
| Pixel Accuracy | 81.10% | 78.65% |
| mIoU | 0.4977 | 0.3993 |
| Dice Score | 0.6341 | 0.5098 |
| DPA Promedio | 0.9701 | 0.9388 |

> Las visualizaciones de predicción por época están disponibles en `results/` después del entrenamiento.

---

## 📄 Licencia

Este proyecto es de uso académico — Universidad Nacional del Centro del Perú (UNCP).
