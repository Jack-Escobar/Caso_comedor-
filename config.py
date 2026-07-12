"""
config.py — Configuración global del proyecto
Smaller U-Net con encoder MobileNetV2
Estimación de Desperdicio Alimentario — Comedor UNCP

Las credenciales de Roboflow y la versión del modelo se cargan desde
variables de entorno (archivo .env en la raíz del proyecto).
Copiar .env.example → .env y rellenar los valores reales.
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

# Ruta para el registro histórico de predicciones en vivo
DATA_DIR              = os.path.join(BASE_DIR, "data")
PREDICTIONS_LOG_CSV   = os.path.join(DATA_DIR, "registro_predicciones.csv")

# ── Versión del modelo activo ──────────────────────────────────
# Si MODEL_VERSION está vacío usa la raíz de cada carpeta (modo
# flat, compatible con los checkpoints ya existentes).
# Si está definido (ej. "v3_experimento") crea subcarpetas
# automáticamente: checkpoints/v3_experimento/, results/v3_experimento/, etc.
MODEL_VERSION = os.getenv("MODEL_VERSION", "").strip()

_sub = MODEL_VERSION if MODEL_VERSION else ""

CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints", _sub) if _sub else os.path.join(BASE_DIR, "checkpoints")
LOGS_DIR        = os.path.join(BASE_DIR, "logs",        _sub) if _sub else os.path.join(BASE_DIR, "logs")
RESULTS_DIR     = os.path.join(BASE_DIR, "results",     _sub) if _sub else os.path.join(BASE_DIR, "results")

# Crear directorios si no existen
for _dir in [CHECKPOINTS_DIR, LOGS_DIR, RESULTS_DIR, DATA_DIR]:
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
CLASS_NAMES  = ["fondo", "arroz", "papa", "pollo", "salsa"]

# Paleta de colores RGB por clase (mismo orden que CLASS_NAMES).
# Actualizar si se cambian las clases.
CLASS_COLORS = [
    [ 30,  30,  30],   # 0: fondo  — gris oscuro
    [240, 240, 240],   # 1: arroz  — blanco/crema
    [230, 190,  80],   # 2: papa   — amarillo ocre
    [180, 110,  60],   # 3: pollo  — marrón/carne
    [220,  60,  50],   # 4: salsa  — rojo/naranja
]

# Subconjunto de clases que representan desperdicio alimentario
# (excluye fondos, charolas, platos, etc.)
_BACKGROUND = {"fondo", "charola", "plato", "vaso", "background", "fondo/charola"}
FOOD_CLASSES = [c for c in CLASS_NAMES if c.lower() not in _BACKGROUND]

# ============================================================
# PARAMETROS OPERATIVOS DE LA INTERFAZ
# ============================================================
DEFAULT_CHECKPOINT = "best_model.pth"
OTHER_OPTION_LABEL = "Otro"
TURNOS = ["Desayuno", "Almuerzo", "Cena", OTHER_OPTION_LABEL]
OBSERVACIONES_MAX_LEN = 500
EVIDENCE_INSUFFICIENT_THRESHOLD = 10
EVIDENCE_OPERATIVE_THRESHOLD = 20
FOOD_CLASS_COLOR_MAP = {
    "arroz": "#f0f0f0",
    "papa": "#e6be50",
    "pollo": "#b46e3c",
    "salsa": "#dc3c32",
    "sin_residuo_detectado": "#64748b",
}

# Pesos de clase para pérdida ponderada (ajustar si hay desbalance severo)
CLASS_WEIGHTS = [1.0] * NUM_CLASSES

# ============================================================
# MODELO — SMALLER U-NET CON ENCODER MOBILENETV2
# ============================================================
ENCODER_NAME     = "mobilenet_v2"          # encoder preentrenado
ENCODER_WEIGHTS  = "imagenet"              # pesos preentrenados
ARCHITECTURE     = "Unet"                  # arquitectura (smp)
DECODER_CHANNELS = (256, 128, 64, 32, 16)  # decoder reducido ("Smaller")

# ============================================================
# ENTRENAMIENTO
# ============================================================
IMAGE_HEIGHT = 256
IMAGE_WIDTH  = 256
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", 16))
NUM_EPOCHS   = int(os.getenv("NUM_EPOCHS", 50))
LEARNING_RATE           = float(os.getenv("LEARNING_RATE", 1e-4))
WEIGHT_DECAY            = 1e-5
LR_SCHEDULER            = "ReduceLROnPlateau"
LR_PATIENCE             = 5
LR_FACTOR               = 0.5
EARLY_STOPPING_PATIENCE = 10

# ============================================================
# NORMALIZACIÓN (MobileNetV2 preentrenado con ImageNet)
# ============================================================
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ============================================================
# DISPOSITIVO
# ============================================================
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = True if DEVICE == "cuda" else False
NUM_WORKERS = 4

# ============================================================
# ROBOFLOW — leído desde variables de entorno (.env)
# ============================================================
ROBOFLOW_API_KEY   = os.getenv("ROBOFLOW_API_KEY",   "")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "")
ROBOFLOW_PROJECT   = os.getenv("ROBOFLOW_PROJECT",   "")
ROBOFLOW_VERSION   = int(os.getenv("ROBOFLOW_VERSION", 2))

# ============================================================
# SEMILLA DE REPRODUCIBILIDAD
# ============================================================
SEED = int(os.getenv("SEED", 42))

# ============================================================
# DETECTOR AUTOMÁTICO DE CHAROLA (OpenCV)
# ============================================================
# Rango de color HSV para la charola metálica (gris/plata).
# H: 0-180, S: 0-255, V: 0-255
# Para charola metálica brillante: baja saturación, valor medio-alto.
# Modifica estos valores si la charola tiene otro color:
#   - Plástico azul:  TRAY_HSV_LOWER=[90,50,50],  TRAY_HSV_UPPER=[130,255,255]
#   - Plástico rojo:  TRAY_HSV_LOWER=[0,100,100],  TRAY_HSV_UPPER=[10,255,255]
#   - Metal (plata):  TRAY_HSV_LOWER=[0,0,60],      TRAY_HSV_UPPER=[180,50,210]
TRAY_HSV_LOWER = [0,   0,  60]   # Metal gris claro por defecto
TRAY_HSV_UPPER = [180, 50, 210]

# Porcentaje mínimo del área del frame que debe cubrir la charola
# para ser considerada "presente". Valor entre 0.0 y 1.0.
TRAY_MIN_AREA_PCT = 0.30

# Cantidad de píxeles que cambian entre frames para considerar
# que hay movimiento significativo (ruido normal de cámara ≈ 500-1000).
TRAY_MOTION_THRESHOLD = 1500

# Frames consecutivos sin movimiento con charola detectada
# necesarios para confirmar estabilidad antes de disparar la captura.
TRAY_STABLE_FRAMES_REQUIRED = 18   # ≈ 0.6 s a 30 FPS

# Frames consecutivos sin charola necesarios para confirmar
# que fue retirada y reiniciar el ciclo de detección.
TRAY_ABSENT_FRAMES_REQUIRED = 20   # ≈ 0.7 s a 30 FPS

# Tolerancia de ángulo (grados) para considerar el contorno rectangular.
TRAY_RECT_ANGLE_TOL = 20.0

# Relación de aspecto esperada de la charola (ancho/alto).
# Valor aproximado para charola estándar de comedor.
# Se permite una tolerancia de ±TRAY_ASPECT_TOL.
TRAY_EXPECTED_ASPECT = 1.40
TRAY_ASPECT_TOL      = 0.40
