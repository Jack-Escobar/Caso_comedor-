<div align="center">

# 🍽️ Food Waste Estimation — Comedor UNCP

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/Licencia-MIT-22c55e">
  <img alt="Status" src="https://img.shields.io/badge/Estado-Entrenado%20v2-blue">
</p>

**Segmentación semántica de charolas universitarias para cuantificar el desperdicio alimentario.**  
Arquitectura *Smaller U-Net* con encoder *MobileNetV2* preentrenado en ImageNet.  
Proyecto de investigación — Universidad Nacional del Centro del Perú (UNCP).

[Ver resultados del entrenamiento](#-resultados) · [Instalar](#-instalación) · [Documentación adicional](docs/)

</div>

---

## 📋 Tabla de Contenidos

- [Descripción](#-descripción)
- [Arquitectura](#-arquitectura)
- [Estructura del Repositorio](#-estructura-del-repositorio)
- [Requisitos](#-requisitos)
- [Instalación](#-instalación)
- [Configuración de credenciales](#-configuración-de-credenciales)
- [Flujo de trabajo](#-flujo-de-trabajo)
  - [1. Descarga del dataset](#1-descarga-del-dataset)
  - [2. Entrenamiento](#2-entrenamiento)
  - [3. Evaluación](#3-evaluación)
  - [4. Aplicación web](#4-aplicación-web)
- [Clases de segmentación](#-clases-de-segmentación)
- [Métricas](#-métricas)
- [Resultados](#-resultados)
- [Modelos entrenados](#-modelos-entrenados)
- [Changelog](#-changelog)
- [Licencia](#-licencia)

---

## 🎯 Descripción

Este proyecto implementa un sistema de visión computacional para estimar el **porcentaje de desperdicio alimentario** en el comedor universitario de la UNCP. El modelo recibe fotografías de charolas y produce una máscara de segmentación semántica que identifica los ingredientes restantes.

**✨ Arquitectura Dinámica Multi-Versión**: El repositorio soporta entrenar y cargar múltiples modelos con diferentes configuraciones de clases de manera simultánea. La aplicación Streamlit se reconfigura de forma automática leyendo un archivo `.json` de metadatos asociado a cada checkpoint.

Ejemplo de la configuración base actual (v2):

| Clase | Descripción |
|-------|-------------|
| `fondo` | Charola, cubiertos, área vacía |
| `arroz` | Restos de arroz |
| `papa` | Restos de papa |
| `pollo` | Restos de pollo |
| `salsa` | Restos de salsa |

Con estas máscaras se calcula qué porcentaje del área total del plato está ocupado por comida (basado en la suma de ingredientes), estimando así el nivel de desperdicio.

---

## 🏗️ Arquitectura

```
Imagen de charola (256×256)
        │
        ▼
┌────────────────────┐
│  Encoder           │  MobileNetV2 preentrenado (ImageNet)
│  MobileNetV2       │  Transfer Learning para convergencia rápida
└────────┬───────────┘
         │  skip connections
         ▼
┌────────────────────┐
│  Decoder U-Net     │  Canales: (256, 128, 64, 32, 16)
│  (Smaller variant) │  Versión reducida para RTX 3060 6 GB
└────────┬───────────┘
         │
         ▼
  Máscara [5 clases]   →  % de área por ingrediente
```

**Función de pérdida combinada**: CrossEntropyLoss + DiceLoss  
**Optimizador**: Adam + ReduceLROnPlateau (patience=5, factor=0.5)

---

## 📁 Estructura del Repositorio

```text
Caso_comedor_U/
│
├── .env.example                # 🔑 Plantilla de variables de entorno (copiar → .env)
├── config.py                   # ⚙️  Configuración global dinámica
├── train.py                    # 🏋️  Script principal de entrenamiento
├── evaluate.py                 # 📊  Evaluación final sobre el conjunto test
├── roboflow_download.py        # ⬇️  Descarga y conversión del dataset desde Roboflow
├── requirements.txt            # 📌  Dependencias Python
│
├── src/                        # 📦  Módulos del núcleo ML
│   ├── __init__.py
│   ├── model.py                #     Arquitectura U-Net + CombinedLoss
│   ├── dataset.py              #     Dataset PyTorch + transformaciones Albumentations
│   ├── utils.py                #     Checkpoints, logging CSV, visualizaciones
│   └── metrics.py              #     Pixel Accuracy, IoU, Dice, DPA
│
├── app/                        # 🌐  Aplicación web Streamlit dinámica
│   ├── main.py                 #     Interfaz principal adaptativa (5 pestañas)
│   ├── inference.py            #     Carga del modelo, metadatos y preprocesamiento
│   ├── detector.py             #     Clase TrayDetector para captura automática y estabilidad
│   ├── data/                   #     Gestión de esquemas, migraciones y repositorios de datos
│   ├── stats/                  #     Lógica de cálculo estadístico y análisis histórico
│   └── views/                  #     Vistas modulares de la interfaz (dashboard, historial, etc.)
│
├── tests/                      # 🧪  Pruebas unitarias (esquemas, estadísticas, repositorios)
├── test_model/                 # 🤖  Pesos de modelo para entorno de pruebas
│
├── docs/                       # 📚  Documentación adicional
│   └── analisis_viabilidad.md  #     Análisis de viabilidad técnica
│
├── checkpoints/                # 💾  Pesos del modelo entrenado y sus metadatos
│   ├── best_model.pth          #     Mejor modelo v2 (mIoU validación)
│   ├── best_model.json         #     Metadatos auto-generados para v2
│   ├── best_model_v1.pth       #     Referencia histórica v1
│   ├── best_model_v1.json      #     Metadatos para v1
│   └── v3_experimento/         #     (Ejemplo de directorio versionado auto-generado)
│
├── logs/                       # 📈  Métricas de entrenamiento (subdivididas por versión)
│   ├── training_log.csv        #     Log completo v2
│   └── training_log_v1.csv     #     Log histórico v1
│
├── results/                    # 🖼️  Visualizaciones (subdivididas por versión)
│   ├── training_curves.png     #     Curvas de loss/métricas v2
│   ├── pred_epoch*_val.png     #     Predicciones por época v2
│   └── resultados_v1/          #     Resultados históricos v1
│
├── data/                       # 📁  Archivos de registro y base de datos
│   └── registro_predicciones.csv #   Historial de capturas automáticas
│
└── dataset/                    # 🗂️  Dataset (NO incluido — descargar con roboflow_download.py)
    ├── train/  {images/, masks/}
    ├── val/    {images/, masks/}
    └── test/   {images/, masks/}
```

> **Nota sobre modelos y resultados**: Los pesos entrenados (`checkpoints/`) y las visualizaciones (`results/`) están versionados en el repositorio para facilitar la reproducibilidad. El dataset **no** se incluye por su tamaño; se descarga con `roboflow_download.py`.

---

## ⚙️ Requisitos

- Python 3.10+
- GPU con CUDA 12.x (recomendado: RTX 3060 6 GB o superior)
- Cuenta en [Roboflow](https://roboflow.com) con el proyecto anotado

### Dependencias principales

| Librería | Versión mínima |
|---|---|
| torch + torchvision | ≥ 2.1.0 (CUDA 12.1) |
| segmentation-models-pytorch | ≥ 0.3.3 |
| albumentations | ≥ 1.3.1 |
| streamlit | ≥ 1.35.0 |
| python-dotenv | ≥ 1.0.0 |
| opencv-python | ≥ 4.8.0 |
| pandas | ≥ 2.0.0 |

---

## 🚀 Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/<tu-usuario>/Caso_comedor_U.git
cd Caso_comedor_U
```

### 2. Crear y activar entorno virtual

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

## 🔑 Configuración de credenciales y versiones

Las credenciales de Roboflow y la versión de entrenamiento se gestionan mediante variables de entorno. **Nunca** deben escribirse directamente en el código fuente ni subirse al repositorio.

### Paso 1 — Crear el archivo `.env`

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

### Paso 2 — Editar `.env` con tus valores

```env
ROBOFLOW_API_KEY=tu_clave_real_aqui
ROBOFLOW_WORKSPACE=tu_workspace_slug
ROBOFLOW_PROJECT=tu_proyecto
ROBOFLOW_VERSION=2

# (Opcional) Define una versión para aislar tu entrenamiento:
MODEL_VERSION=v3_experimento
```

> **Nota sobre `MODEL_VERSION`**: Al definir esta variable, el script `train.py` guardará automáticamente los checkpoints (y sus JSON), logs y resultados en subdirectorios aislados (ej. `checkpoints/v3_experimento/`). Si la dejas vacía, usará la raíz para mantener la compatibilidad hacia atrás.
>
> **Seguridad**: El archivo `.env` está en `.gitignore` y nunca se sube a Git. Solo el archivo `.env.example` (con placeholders) es parte del repositorio.

---

## 🔄 Flujo de Trabajo

### 1. Descarga del Dataset

Asegúrate de tener tu proyecto anotado en Roboflow con las 5 clases (`fondo`, `arroz`, `papa`, `pollo`, `salsa`), luego ejecuta:

```bash
python roboflow_download.py
```

Descarga en formato COCO, convierte polígonos a máscaras PNG y organiza todo en `dataset/train/`, `dataset/val/` y `dataset/test/`.

---

### 2. Entrenamiento

```bash
# Entrenamiento estándar (50 épocas)
python train.py

# Reanudar desde el último checkpoint
python train.py --resume

# Verificar convergencia (overfit de un batch)
python train.py --overfit_test
```

**Artefactos generados automáticamente:**

| Archivo | Descripción |
|---------|-------------|
| `checkpoints/best_model.pth` | Mejor modelo por mIoU de validación |
| `checkpoints/last_model.pth` | Estado del último epoch |
| `logs/training_log.csv` | Métricas por época (loss, PA, mIoU, Dice, DPA) |
| `results/pred_epoch*_val.png` | Visualizaciones cada 5 épocas |
| `results/training_curves.png` | Curvas de entrenamiento finales |

---

### 3. Evaluación

```bash
# Evaluar con el mejor modelo (por defecto)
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

Abre `http://localhost:8501`. La app incluye 5 pestañas principales:

| Pestaña | Descripción |
|---------|-------------|
| 🔍 **Probar Modelo** | Sube una imagen o usa la **Cámara Local**. Permite inferencia en vivo, captura manual o **Captura Automática Inteligente**. |
| 📋 **Historial de Capturas** | Muestra los registros persistentes guardados en `registro_predicciones.csv` con gráficas y filtros por fecha. |
| 📈 **Curvas de Entrenamiento** | Gráfica interactiva de loss/métricas + tabla CSV de la versión activa. |
| 🎞️ **Evolución por Época** | Slider para ver predicciones epoch a epoch aisladas de la versión seleccionada. |
| 📊 **Métricas Detalladas** | Gráficas por fase y estadísticas comparativas precisas. |

**Modo de Captura Automática**: En la pestaña de pruebas, si activas la cámara local, puedes encender la captura automática. El sistema evalúa en tiempo real contornos (por color y forma) y la estabilidad de movimiento. Capturará la charola solo cuando esté perfectamente inmóvil y encuadrada.

Desde el **sidebar** puedes calibrar la sensibilidad del detector en vivo, y explorar todos los modelos disponibles en la carpeta `checkpoints/` (incluyendo subdirectorios). Al seleccionar uno, toda la interfaz y las gráficas se **adaptan automáticamente** a los metadatos `.json` del modelo.

---

## 🏷️ Clases de Segmentación

| Índice | Nombre | Color | Descripción |
|--------|--------|-------|-------------|
| 0 | `fondo` | ⬛ Gris oscuro `#1e1e1e` | Charola, cubiertos, área vacía |
| 1 | `arroz` | ⬜ Blanco/crema `#f0f0f0` | Restos de arroz |
| 2 | `papa` | 🟡 Amarillo ocre `#e6be50` | Restos de papa |
| 3 | `pollo` | 🟤 Marrón `#b46e3c` | Restos de pollo |
| 4 | `salsa` | 🔴 Rojo `#dc3c32` | Restos de salsa |

---

## 📊 Métricas

| Métrica | Descripción |
|---------|-------------|
| **Pixel Accuracy (PA)** | Porcentaje de píxeles clasificados correctamente |
| **mIoU** | Intersection over Union promedio sobre todas las clases |
| **Dice Score** | Coeficiente de Sørensen-Dice (robusto ante desbalance) |
| **DPA** | Distribución de Precisión de Área — qué tan bien estima el modelo el % de área por clase |

> El **DPA de ingredientes** es la métrica más relevante para el objetivo del proyecto.

---

## 📈 Resultados

### Versión 2 (actual) — 50 épocas, encoder MobileNetV2

| Métrica | Train (ép. 50) | Val (ép. 50) |
|---------|:--------------:|:------------:|
| Loss | 0.8150 | 0.7673 |
| Pixel Accuracy | 89.28% | 91.58% |
| mIoU | 0.4684 | 0.4943 |
| Dice Score | 0.5741 | 0.5957 |
| DPA Promedio | 0.9801 | 0.9823 |

> Las visualizaciones de predicción por época están disponibles en [`results/`](results/).

### Versión 1 (histórica)

Los resultados de la primera versión del entrenamiento están disponibles en [`results/resultados_v1/`](results/resultados_v1/) y el log en [`logs/training_log_v1.csv`](logs/training_log_v1.csv).

---

## 💾 Modelos Entrenados

Los pesos del modelo están incluidos directamente en el repositorio para facilitar la reproducibilidad y el uso inmediato sin necesidad de re-entrenar:

| Archivo | Versión | Descripción | Tamaño |
|---------|---------|-------------|--------|
| `checkpoints/best_model.pth` | v2 | Mejor mIoU en validación | ~76 MB |
| `checkpoints/last_model.pth` | v2 | Estado al finalizar época 50 | ~76 MB |
| `checkpoints/best_model_v1.pth` | v1 | Referencia histórica v1 | ~76 MB |
| `checkpoints/last_model_v1.pth` | v1 | Referencia histórica v1 | ~76 MB |

Para usar un modelo directamente sin entrenar:

```bash
# Lanzar la app con el modelo ya cargado
python -m streamlit run app/main.py
```

---

## 📝 Changelog

Ver [`CHANGELOG.md`](CHANGELOG.md) para el historial completo de cambios.

---

## 📄 Licencia

Este proyecto es de uso **académico** — Universidad Nacional del Centro del Perú (UNCP).  
Consulta [`LICENSE`](LICENSE) para más detalles.

---

<div align="center">
<sub>Desarrollado con ❤️ para la investigación en reducción de desperdicio alimentario · UNCP 2026</sub>
</div>
