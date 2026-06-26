"""
config.py — Configuración global del proyecto
Smaller U-Net con encoder MobileNetV2
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import os
import torch

# ============================================================
# RUTAS DEL PROYECTO
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR    = os.path.join(BASE_DIR, "dataset")
TRAIN_IMG_DIR  = os.path.join(DATASET_DIR, "train", "images")
TRAIN_MASK_DIR = os.path.join(DATASET_DIR, "train", "masks")
VAL_IMG_DIR    = os.path.join(DATASET_DIR, "val",   "images")
VAL_MASK_DIR   = os.path.join(DATASET_DIR, "val",   "masks")
TEST_IMG_DIR   = os.path.join(DATASET_DIR, "test",  "images")
TEST_MASK_DIR  = os.path.join(DATASET_DIR, "test",  "masks")

CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
LOGS_DIR        = os.path.join(BASE_DIR, "logs")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")

# Crear directorios si no existen
for _dir in [CHECKPOINTS_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ============================================================
# CLASES DE SEGMENTACIÓN
# ============================================================
# 0 → Fondo / Charola / Cubiertos
# 1 → Sobras de Comida (desperdicio)
NUM_CLASSES = 4
CLASS_NAMES = ["charola", "comida", "plato", "vaso"]

# Pesos de clase para pérdida ponderada (ajustar si hay desbalance severo)
# Si la clase "comida" es minoritaria, aumentar su peso.
CLASS_WEIGHTS = [1.2, 1.0, 1.5, 1.5]  # [Fondo, Comida]

# ============================================================
# MODELO — SMALLER U-NET CON ENCODER MOBILENETV2
# ============================================================
ENCODER_NAME       = "mobilenet_v2"      # encoder preentrenado
ENCODER_WEIGHTS    = "imagenet"          # pesos preentrenados
ARCHITECTURE       = "Unet"             # arquitectura de segmentation-models-pytorch
DECODER_CHANNELS   = (256, 128, 64, 32, 16)  # canales del decoder (versión reducida / "Smaller")

# ============================================================
# ENTRENAMIENTO
# ============================================================
IMAGE_HEIGHT = 256          # altura de imagen de entrada
IMAGE_WIDTH  = 256          # ancho de imagen de entrada
BATCH_SIZE   = 16           # funciona bien con RTX 3060 6GB en 256x256
NUM_EPOCHS   = 50
LEARNING_RATE      = 1e-4
WEIGHT_DECAY       = 1e-5
LR_SCHEDULER       = "ReduceLROnPlateau"
LR_PATIENCE        = 5      # épocas sin mejora antes de reducir LR
LR_FACTOR          = 0.5    # factor de reducción del LR
EARLY_STOPPING_PATIENCE = 10  # paciencia para early stopping

# ============================================================
# NORMALIZACIÓN (MobileNetV2 preentrenado con ImageNet)
# ============================================================
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ============================================================
# DISPOSITIVO
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY   = True if DEVICE == "cuda" else False
NUM_WORKERS  = 4  # hilos del DataLoader (ajustar según CPU)

# ============================================================
# ROBOFLOW
# ============================================================
ROBOFLOW_API_KEY    = "ROBOFLOW_API_KEY"       # reemplazar con tu clave
ROBOFLOW_WORKSPACE  = "ROBOFLOW_WORKSPACE"     # nombre del workspace
ROBOFLOW_PROJECT    = "ROBOFLOW_PROJECT"      # nombre del proyecto
ROBOFLOW_VERSION    = 1                       # versión del dataset

# ============================================================
# SEMILLA DE REPRODUCIBILIDAD
# ============================================================
SEED = 42
