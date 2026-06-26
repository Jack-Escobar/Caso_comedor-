"""
app/inference.py — Módulo de inferencia para la App Streamlit
Carga el modelo U-Net, preprocesa imágenes y ejecuta predicciones.
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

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
# COLORES POR CLASE (igual que utils.py)
# ============================================================
CLASS_COLORS = [
    [30,  30,  30],   # 0: charola  — gris oscuro
    [255, 140,  0],   # 1: comida   — naranja
    [100, 150, 255],  # 2: plato    — azul claro
    [100, 255, 150],  # 3: vaso     — verde claro
]


# ============================================================
# CARGA DEL MODELO (cacheado para no recargar en cada interacción)
# ============================================================

@st.cache_resource(show_spinner="Cargando modelo…")
def load_model(checkpoint_name: str) -> torch.nn.Module:
    """
    Carga el modelo U-Net desde un checkpoint .pth guardado en checkpoints/.

    Args:
        checkpoint_name: Nombre del archivo (e.g. 'best_model.pth').

    Returns:
        Modelo en modo eval listo para inferencia.
    """
    model = build_model()
    ckpt_path = os.path.join(config.CHECKPOINTS_DIR, checkpoint_name)

    if not os.path.exists(ckpt_path):
        st.error(f"❌ Checkpoint no encontrado: {ckpt_path}")
        st.stop()

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def list_checkpoints() -> list[str]:
    """Devuelve la lista de archivos .pth disponibles en checkpoints/."""
    ckpt_dir = config.CHECKPOINTS_DIR
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".pth")])


# ============================================================
# PREPROCESAMIENTO
# ============================================================

def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    """
    Redimensiona y normaliza una imagen PIL al formato esperado por el modelo.

    Args:
        pil_image: Imagen PIL en cualquier modo.

    Returns:
        Tensor [1, 3, H, W] normalizado con la media/std de ImageNet.
    """
    # Convertir a RGB y redimensionar
    img = pil_image.convert("RGB").resize(
        (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
    )
    arr = np.array(img, dtype=np.float32) / 255.0

    # Normalización ImageNet
    mean = np.array(config.MEAN, dtype=np.float32)
    std  = np.array(config.STD,  dtype=np.float32)
    arr  = (arr - mean) / std

    # [H, W, 3] → [1, 3, H, W]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


# ============================================================
# INFERENCIA
# ============================================================

def run_inference(
    model: torch.nn.Module,
    pil_image: Image.Image,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Ejecuta la inferencia sobre una imagen PIL.

    Args:
        model    : Modelo cargado y en modo eval.
        pil_image: Imagen de entrada.

    Returns:
        - pred_mask  : Máscara predicha [H, W] con índices de clase.
        - overlay_rgb: Superposición de la imagen original + máscara (RGB uint8).
        - stats      : Diccionario con porcentajes por clase y % de comida en plato.
    """
    tensor = preprocess_image(pil_image)

    with torch.no_grad():
        logits = model(tensor)                    # [1, C, H, W]
        pred   = torch.argmax(logits, dim=1)      # [1, H, W]
        pred_mask = pred.squeeze(0).cpu().numpy() # [H, W]

    # ── Imagen original redimensionada para la superposición ──
    img_resized = np.array(
        pil_image.convert("RGB").resize(
            (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
        ),
        dtype=np.uint8,
    )

    # ── Overlay semitransparente ──
    overlay = img_resized.copy()
    for c in range(config.NUM_CLASSES):
        mask_c = pred_mask == c
        overlay[mask_c] = (
            0.45 * np.array(CLASS_COLORS[c]) +
            0.55 * overlay[mask_c]
        ).astype(np.uint8)

    # ── Estadísticas por clase ──
    total_pixels = pred_mask.size
    stats = {}
    for c, name in enumerate(config.CLASS_NAMES):
        n_pixels = int(np.sum(pred_mask == c))
        stats[name] = {
            "pixels": n_pixels,
            "pct_total": round(100.0 * n_pixels / total_pixels, 2),
        }

    # ── % de comida relativo al área del plato ──
    n_plato  = stats.get("plato",  {}).get("pixels", 0)
    n_comida = stats.get("comida", {}).get("pixels", 0)
    if n_plato + n_comida > 0:
        stats["pct_comida_en_plato"] = round(
            100.0 * n_comida / (n_plato + n_comida), 2
        )
    else:
        stats["pct_comida_en_plato"] = 0.0

    return pred_mask, overlay, stats


# ============================================================
# VISUALIZACIÓN — máscara coloreada
# ============================================================

def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convierte una máscara [H, W] de índices a imagen RGB [H, W, 3]."""
    h, w = mask.shape
    rgb  = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in enumerate(CLASS_COLORS):
        rgb[mask == c] = color
    return rgb
