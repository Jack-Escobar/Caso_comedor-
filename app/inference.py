"""
app/inference.py — Módulo de inferencia para la App Streamlit
Carga el modelo U-Net con metadatos dinámicos, preprocesa imágenes
y ejecuta predicciones adaptándose a distintas versiones del modelo.
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

import streamlit as st

# ── Añadir raíz del proyecto al path para importar config y model ──
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from src.model import build_model


# ============================================================
# COLORES FALLBACK (se usan si el .json no existe)
# ============================================================
_FALLBACK_COLORS = config.CLASS_COLORS


# ============================================================
# DESCUBRIMIENTO DE CHECKPOINTS (recursivo)
# ============================================================

def list_checkpoints() -> list[str]:
    """
    Escanea recursivamente checkpoints/ y devuelve rutas relativas
    de todos los archivos .pth encontrados (orden alfabético).

    Ejemplos de rutas retornadas:
        "best_model.pth"
        "v3_experimento/best_model.pth"
    """
    base = os.path.join(config.BASE_DIR, "checkpoints")
    if not os.path.isdir(base):
        return []

    found = []
    for root, _dirs, files in os.walk(base):
        for fname in files:
            if fname.endswith(".pth"):
                rel = os.path.relpath(os.path.join(root, fname), base)
                found.append(rel.replace("\\", "/"))
    return sorted(found)


# ============================================================
# METADATOS DEL MODELO (cacheados)
# ============================================================

@st.cache_resource
def load_metadata(checkpoint_rel_path: str) -> dict:
    """
    Carga el archivo .json de metadatos asociado al checkpoint.
    Si no existe, devuelve un dict construido desde config.

    Args:
        checkpoint_rel_path: Ruta relativa desde checkpoints/ (ej. "best_model.pth")

    Returns:
        Diccionario con: num_classes, class_names, food_classes, colors,
        results_dir, log_csv, model_name.
    """
    base = os.path.join(config.BASE_DIR, "checkpoints")
    pth_path  = os.path.join(base, checkpoint_rel_path)
    json_path = os.path.splitext(pth_path)[0] + ".json"

    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ── Fallback: construir desde config activo ──
    results_rel = os.path.relpath(config.RESULTS_DIR, config.BASE_DIR).replace("\\", "/")
    log_rel     = os.path.relpath(
        os.path.join(config.LOGS_DIR, "training_log.csv"), config.BASE_DIR
    ).replace("\\", "/")

    return {
        "model_name"  : checkpoint_rel_path,
        "version"     : "unknown",
        "num_classes" : config.NUM_CLASSES,
        "class_names" : config.CLASS_NAMES,
        "food_classes": config.FOOD_CLASSES,
        "colors"      : config.CLASS_COLORS,
        "results_dir" : results_rel,
        "log_csv"     : log_rel,
    }


# ============================================================
# CARGA DEL MODELO (cacheado)
# ============================================================

@st.cache_resource(show_spinner="Cargando modelo…")
def load_model(checkpoint_rel_path: str, num_classes: int) -> torch.nn.Module:
    """
    Instancia y carga el modelo U-Net desde un checkpoint .pth.
    La caché usa (checkpoint_rel_path, num_classes) como clave, por lo
    que modelos con distintas clases coexisten sin conflicto.

    Args:
        checkpoint_rel_path: Ruta relativa desde checkpoints/.
        num_classes        : Número de clases del modelo (tomado del metadata).

    Returns:
        Modelo en modo eval listo para inferencia.
    """
    base      = os.path.join(config.BASE_DIR, "checkpoints")
    ckpt_path = os.path.join(base, checkpoint_rel_path)

    if not os.path.exists(ckpt_path):
        st.error(f"❌ Checkpoint no encontrado: {ckpt_path}")
        st.stop()

    model = build_model(num_classes=num_classes)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


# ============================================================
# PREPROCESAMIENTO
# ============================================================

def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    """
    Redimensiona y normaliza una imagen PIL al formato esperado por el modelo.

    Returns:
        Tensor [1, 3, H, W] normalizado con la media/std de ImageNet.
    """
    img = pil_image.convert("RGB").resize(
        (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
    )
    arr  = np.array(img, dtype=np.float32) / 255.0
    mean = np.array(config.MEAN, dtype=np.float32)
    std  = np.array(config.STD,  dtype=np.float32)
    arr  = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


# ============================================================
# INFERENCIA
# ============================================================

def run_inference(
    model   : torch.nn.Module,
    pil_image: Image.Image,
    metadata : dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la inferencia sobre una imagen PIL usando el modelo y sus metadatos.

    Args:
        model    : Modelo cargado en modo eval.
        pil_image: Imagen de entrada.
        metadata : Diccionario de metadatos del modelo (class_names, food_classes, colors).

    Returns:
        - pred_mask  : Máscara predicha [H, W] con índices de clase.
        - overlay_rgb: Superposición imagen original + máscara (RGB uint8).
        - stats      : Dict con porcentajes por clase y clave "pct_comida".
    """
    class_names  = metadata["class_names"]
    food_classes = metadata["food_classes"]
    colors       = metadata["colors"]

    tensor = preprocess_image(pil_image)

    with torch.no_grad():
        logits    = model(tensor)
        pred      = torch.argmax(logits, dim=1)
        pred_mask = pred.squeeze(0).cpu().numpy()

    img_resized = np.array(
        pil_image.convert("RGB").resize(
            (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
        ),
        dtype=np.uint8,
    )

    # ── Overlay semitransparente ──
    overlay = img_resized.copy()
    for c in range(len(class_names)):
        mask_c = pred_mask == c
        if c < len(colors):
            overlay[mask_c] = (
                0.45 * np.array(colors[c]) + 0.55 * overlay[mask_c]
            ).astype(np.uint8)

    # ── Estadísticas por clase ──
    total_pixels = pred_mask.size
    stats: dict = {}
    for c, name in enumerate(class_names):
        n_px = int(np.sum(pred_mask == c))
        stats[name] = {
            "pixels"   : n_px,
            "pct_total": round(100.0 * n_px / total_pixels, 2),
        }

    pct_comida = sum(stats.get(fc, {}).get("pct_total", 0.0) for fc in food_classes)
    stats["pct_comida"] = round(pct_comida, 2)

    return pred_mask, overlay, stats


# ============================================================
# VISUALIZACIÓN — máscara coloreada
# ============================================================

def mask_to_rgb(mask: np.ndarray, colors: Optional[list] = None) -> np.ndarray:
    """
    Convierte una máscara [H, W] de índices a imagen RGB [H, W, 3].

    Args:
        mask  : Array numpy [H, W] con valores enteros de clase.
        colors: Lista de colores RGB. Por defecto usa _FALLBACK_COLORS.
    """
    if colors is None:
        colors = _FALLBACK_COLORS
    h, w = mask.shape
    rgb  = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in enumerate(colors):
        rgb[mask == c] = color
    return rgb
