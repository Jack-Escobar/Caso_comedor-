"""
config.py — Configuración global del proyecto
Smaller U-Net con encoder MobileNetV2
Estimación de Desperdicio Alimentario — Comedor UNCP

Las credenciales de Roboflow se cargan desde variables de entorno
(archivo .env en la raíz del proyecto). Copiar .env.example → .env
y rellenar con los valores reales ANTES de ejecutar
roboflow_download.py.
"""

import os
import torch
from dotenv import load_dotenv

# Cargar variables de entorno desde .env (si existe)
load_dotenv()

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
# 0 → Fondo / Plato vacío / No-ingrediente
# 1 → Arroz
# 2 → Papa
# 3 → Pollo
# 4 → Salsa
NUM_CLASSES = 5
CLASS_NAMES = ["fondo", "arroz", "papa", "pollo", "salsa"]

# Pesos de clase para pérdida ponderada (ajustar si hay desbalance severo)
CLASS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0]

# ============================================================
# MODELO — SMALLER U-NET CON ENCODER MOBILENETV2
# ============================================================
ENCODER_NAME       = "mobilenet_v2"              # encoder preentrenado
ENCODER_WEIGHTS    = "imagenet"                  # pesos preentrenados
ARCHITECTURE       = "Unet"                      # architecture (smp)
DECODER_CHANNELS   = (256, 128, 64, 32, 16)     # decoder reducido ("Smaller")

# ============================================================
# ENTRENAMIENTO
# ============================================================
IMAGE_HEIGHT = 256          # altura de imagen de entrada
IMAGE_WIDTH  = 256          # ancho de imagen de entrada
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", 16))
NUM_EPOCHS   = int(os.getenv("NUM_EPOCHS", 50))
LEARNING_RATE      = float(os.getenv("LEARNING_RATE", 1e-4))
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
# ROBOFLOW — leído desde variables de entorno (.env)
# ============================================================
ROBOFLOW_API_KEY    = os.getenv("ROBOFLOW_API_KEY",    "")
ROBOFLOW_WORKSPACE  = os.getenv("ROBOFLOW_WORKSPACE",  "")
ROBOFLOW_PROJECT    = os.getenv("ROBOFLOW_PROJECT",    "")
ROBOFLOW_VERSION    = int(os.getenv("ROBOFLOW_VERSION", 2))

# ============================================================
# SEMILLA DE REPRODUCIBILIDAD
# ============================================================
SEED = int(os.getenv("SEED", 42))
