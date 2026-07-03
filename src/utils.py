"""
src/utils.py — Funciones auxiliares del proyecto
Checkpoints, visualización de predicciones, logging y reproducibilidad.
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import json
import os
import sys
import random
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # Sin pantalla (servidor/scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Asegurar que la raíz del proyecto esté en sys.path para importar config
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config


# ============================================================
# REPRODUCIBILIDAD
# ============================================================

def set_seed(seed: int = config.SEED):
    """Fija la semilla aleatoria para reproducibilidad completa."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    print(f"[Seed] Semilla fijada en {seed}")


# ============================================================
# CHECKPOINTS
# ============================================================

def save_model_metadata(filename: str = "best_model.pth") -> str:
    """
    Guarda un archivo JSON con los metadatos del modelo junto al checkpoint.
    Lee la configuración activa de ``config`` en el momento del guardado.

    Args:
        filename: Nombre del archivo .pth (se usa la misma base para el .json).

    Returns:
        Ruta absoluta del archivo JSON generado.
    """
    # Rutas relativas al BASE_DIR para portabilidad
    results_rel = os.path.relpath(config.RESULTS_DIR, config.BASE_DIR).replace("\\", "/")
    log_rel     = os.path.relpath(
        os.path.join(config.LOGS_DIR, "training_log.csv"), config.BASE_DIR
    ).replace("\\", "/")

    metadata = {
        "model_name"  : f"Smaller U-Net {config.MODEL_VERSION or 'latest'} — Comedor UNCP",
        "version"     : config.MODEL_VERSION or "latest",
        "architecture": config.ARCHITECTURE,
        "encoder"     : config.ENCODER_NAME,
        "num_classes" : config.NUM_CLASSES,
        "class_names" : config.CLASS_NAMES,
        "food_classes": config.FOOD_CLASSES,
        "colors"      : config.CLASS_COLORS,
        "results_dir" : results_rel,
        "log_csv"     : log_rel,
    }

    json_name = os.path.splitext(filename)[0] + ".json"
    json_path = os.path.join(config.CHECKPOINTS_DIR, json_name)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)
    print(f"[Metadata]   Guardada en: {json_path}")
    return json_path


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    filename: str = "best_model.pth",
):
    """
    Guarda el estado del modelo y del optimizador.
    Genera automáticamente el archivo de metadatos ``.json`` junto al ``.pth``.

    Args:
        model    : El modelo U-Net.
        optimizer: El optimizador (e.g. AdamW).
        epoch    : Época actual.
        metrics  : Diccionario de métricas de validación.
        filename : Nombre del archivo (guardado en config.CHECKPOINTS_DIR).
    """
    path = os.path.join(config.CHECKPOINTS_DIR, filename)
    state = {
        "epoch"     : epoch,
        "state_dict": model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "metrics"   : metrics,
    }
    torch.save(state, path)
    print(f"[Checkpoint] Guardado en: {path} (época {epoch})")
    save_model_metadata(filename)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    filename: str = "best_model.pth",
    device: str = config.DEVICE,
) -> int:
    """
    Carga un checkpoint guardado.

    Args:
        model    : El modelo U-Net (ya instanciado).
        optimizer: El optimizador (opcional, para continuar entrenamiento).
        filename : Nombre del archivo en config.CHECKPOINTS_DIR.
        device   : Dispositivo destino.

    Returns:
        Época en la que fue guardado el checkpoint.
    """
    path = os.path.join(config.CHECKPOINTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint no encontrado: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    epoch   = checkpoint["epoch"]
    metrics = checkpoint.get("metrics", {})
    print(f"[Checkpoint] Cargado desde época {epoch} | Métricas: {metrics}")
    return epoch


# ============================================================
# LOGGING DE MÉTRICAS EN CSV
# ============================================================

class MetricsLogger:
    """
    Registra las métricas de entrenamiento y validación en un archivo CSV
    para posterior análisis y generación de gráficas.
    """

    def __init__(self, filename: str = "training_log.csv"):
        self.path    = os.path.join(config.LOGS_DIR, filename)
        self._header_written = os.path.exists(self.path)

    def log(self, epoch: int, phase: str, metrics: Dict[str, float]):
        """
        Args:
            epoch  : Número de época.
            phase  : 'train' o 'val'.
            metrics: Diccionario con las métricas del paso.
        """
        row = {"epoch": epoch, "phase": phase, "timestamp": datetime.now().isoformat()}
        row.update(metrics)

        write_header = not self._header_written
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)

    def get_path(self) -> str:
        return self.path


# ============================================================
# VISUALIZACIÓN DE PREDICCIONES
# ============================================================

# Paleta de colores por clase — fuente única en config.py
CLASS_COLORS = config.CLASS_COLORS


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """
    Convierte una máscara de índices de clase [H, W] a imagen RGB [H, W, 3].
    """
    h, w = mask.shape
    rgb  = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in enumerate(CLASS_COLORS):
        rgb[mask == c] = color
    return rgb


def denormalize(
    tensor: torch.Tensor,
    mean: List[float] = config.MEAN,
    std: List[float]  = config.STD,
) -> np.ndarray:
    """
    Revierte la normalización ImageNet para visualizar la imagen original.

    Args:
        tensor: Tensor [3, H, W] normalizado.

    Returns:
        Array NumPy [H, W, 3] en rango [0, 255] (uint8).
    """
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def visualize_predictions(
    images: torch.Tensor,
    masks_gt: torch.Tensor,
    logits: torch.Tensor,
    epoch: int,
    phase: str = "val",
    n_samples: int = 4,
    save: bool = True,
):
    """
    Genera una figura comparativa con:
        - Columna 1: Imagen original
        - Columna 2: Máscara ground truth (coloreada)
        - Columna 3: Máscara predicha (coloreada)
        - Columna 4: Superposición de predicción sobre imagen

    Args:
        images   : Tensor [B, 3, H, W] — imágenes normalizadas.
        masks_gt : Tensor [B, H, W]    — máscaras reales.
        logits   : Tensor [B, C, H, W] — salida del modelo.
        epoch    : Número de época actual.
        phase    : 'train' o 'val'.
        n_samples: Número de ejemplos a visualizar.
        save     : Si True, guarda la figura en config.RESULTS_DIR.
    """
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    n     = min(n_samples, images.shape[0])

    fig, axes = plt.subplots(n, 4, figsize=(20, 5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Imagen Original", "Máscara Real", "Predicción", "Superposición"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=13, fontweight="bold")

    for i in range(n):
        img    = denormalize(images[i])
        gt     = masks_gt[i].cpu().numpy()
        pred   = preds[i]
        gt_rgb = mask_to_rgb(gt)
        pr_rgb = mask_to_rgb(pred)

        # Superposición: imagen original + máscara predicha semitransparente
        overlay = img.copy()
        for c in range(1, config.NUM_CLASSES):
            class_px = pred == c
            overlay[class_px] = (
                0.4 * np.array(CLASS_COLORS[c]) +
                0.6 * overlay[class_px]
            ).astype(np.uint8)

        for j, vis in enumerate([img, gt_rgb, pr_rgb, overlay]):
            axes[i, j].imshow(vis)
            axes[i, j].axis("off")

    # Leyenda global
    legend_patches = [
        mpatches.Patch(color=[c / 255 for c in CLASS_COLORS[k]],
                       label=config.CLASS_NAMES[k])
        for k in range(config.NUM_CLASSES)
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=config.NUM_CLASSES, fontsize=11,
               bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(f"Época {epoch} — {phase.upper()}", fontsize=15, fontweight="bold")
    plt.tight_layout()

    if save:
        fname = os.path.join(config.RESULTS_DIR,
                             f"pred_epoch{epoch:03d}_{phase}.png")
        plt.savefig(fname, bbox_inches="tight", dpi=100)
        print(f"[Visualización] Guardada en: {fname}")

    plt.close(fig)


# ============================================================
# GRÁFICA DE CURVAS DE ENTRENAMIENTO
# ============================================================

def plot_training_curves(log_csv_path: str):
    """
    Lee el CSV de logs y genera gráficas de:
        - Pérdida (train vs. val)
        - Pixel Accuracy (val)
        - mIoU (val)
        - Dice Score (val)
        - DPA promedio (val)
    """
    import pandas as pd

    df = pd.read_csv(log_csv_path)
    train_df = df[df["phase"] == "train"]
    val_df   = df[df["phase"] == "val"]

    metrics_to_plot = [
        ("loss",           "Pérdida"),
        ("pixel_accuracy", "Pixel Accuracy"),
        ("mIoU",           "mIoU"),
        ("mean_Dice",      "Dice Score"),
        ("mean_DPA",       "DPA Promedio"),
    ]

    fig, axes = plt.subplots(1, len(metrics_to_plot),
                             figsize=(5 * len(metrics_to_plot), 5))

    for ax, (col, label) in zip(axes, metrics_to_plot):
        if col in train_df.columns:
            ax.plot(train_df["epoch"], train_df[col], label="Train", linewidth=2)
        if col in val_df.columns:
            ax.plot(val_df["epoch"],   val_df[col],   label="Val",   linewidth=2,
                    linestyle="--")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Época")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Curvas de Entrenamiento — Smaller U-Net UNCP",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(config.RESULTS_DIR, "training_curves.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=120)
    print(f"[Curvas] Guardadas en: {out_path}")
    plt.close(fig)
