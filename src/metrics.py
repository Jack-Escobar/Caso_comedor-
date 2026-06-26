"""
src/metrics.py — Métricas de Evaluación para Segmentación Semántica
Implementa: Pixel Accuracy, IoU, Dice Score y DPA.
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import sys
from pathlib import Path
from typing import Dict

import torch
import numpy as np

# Asegurar que la raíz del proyecto esté en sys.path para importar config
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config


# ============================================================
# UTILIDAD INTERNA: CONVERSIÓN DE LOGITS A PREDICCIONES
# ============================================================

def logits_to_preds(logits: torch.Tensor) -> torch.Tensor:
    """
    Convierte logits del modelo a predicciones de clase.

    Args:
        logits: Tensor [B, C, H, W] sin activación final.

    Returns:
        preds: Tensor [B, H, W] con índice de clase predicho por píxel.
    """
    return torch.argmax(logits, dim=1)


# ============================================================
# 1. PIXEL ACCURACY
# ============================================================

def pixel_accuracy(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Proporción de píxeles clasificados correctamente sobre el total.

    ``PA = (Número de píxeles correctamente clasificados) / (Total de píxeles)``

    Args:
        preds   : Tensor [B, H, W] — predicciones de clase (valores enteros).
        targets : Tensor [B, H, W] — ground truth de clase (valores enteros).

    Returns:
        Valor escalar entre 0.0 y 1.0.
    """
    correct = (preds == targets).sum().item()
    total   = targets.numel()
    return correct / total


# ============================================================
# 2. IoU — INTERSECTION OVER UNION (Jaccard Index)
# ============================================================

def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = config.NUM_CLASSES,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Calcula el IoU por clase y el promedio (mIoU).

    ``IoU_c = TP / (TP + FP + FN)``

    Args:
        preds      : Tensor [B, H, W] — predicciones de clase.
        targets    : Tensor [B, H, W] — ground truth de clase.
        num_classes: Número total de clases.
        smooth     : Suavizado para evitar división por cero.

    Returns:
        Diccionario con IoU por clase y mIoU promedio.
    """
    results = {}
    iou_list = []

    for c in range(num_classes):
        pred_c   = (preds   == c)
        target_c = (targets == c)

        intersection = (pred_c & target_c).sum().item()
        union        = (pred_c | target_c).sum().item()

        iou_c = (intersection + smooth) / (union + smooth)
        results[f"iou_{config.CLASS_NAMES[c]}"] = iou_c
        iou_list.append(iou_c)

    results["mIoU"] = float(np.mean(iou_list))
    return results


# ============================================================
# 3. DICE SCORE (F1 Score de Segmentación)
# ============================================================

def dice_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = config.NUM_CLASSES,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Calcula el Dice Score (coeficiente de similitud de Sørensen-Dice) por clase.

    ``Dice_c = 2*TP / (2*TP + FP + FN)``

    Muy útil cuando hay desbalance entre clases.

    Args:
        preds      : Tensor [B, H, W] — predicciones de clase.
        targets    : Tensor [B, H, W] — ground truth de clase.
        num_classes: Número total de clases.
        smooth     : Suavizado para evitar división por cero.

    Returns:
        Diccionario con Dice por clase y Dice promedio.
    """
    results = {}
    dice_list = []

    for c in range(num_classes):
        pred_c   = (preds   == c).float()
        target_c = (targets == c).float()

        intersection = (pred_c * target_c).sum().item()
        total_pixels = pred_c.sum().item() + target_c.sum().item()

        dice_c = (2.0 * intersection + smooth) / (total_pixels + smooth)
        results[f"dice_{config.CLASS_NAMES[c]}"] = dice_c
        dice_list.append(dice_c)

    results["mean_Dice"] = float(np.mean(dice_list))
    return results


# ============================================================
# 4. DPA — DISTRIBUCIÓN DE PRECISIÓN DE ÁREA POR CLASE
# ============================================================

def dpa_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = config.NUM_CLASSES,
    epsilon: float = 1e-8,
) -> Dict[str, float]:
    """
    Calcula el DPA (Distribution of Pixel Area accuracy) por clase.

    ``DPA_c = 1 - | (P_c_pred / T_pred) - (P_c_gt / T_gt) |``

    Un DPA_c = 1.0 indica distribución de área perfecta para la clase c.
    Especialmente relevante para estimar el % de desperdicio alimentario.

    Args:
        preds      : Tensor [B, H, W] — predicciones de clase.
        targets    : Tensor [B, H, W] — ground truth de clase.
        num_classes: Número total de clases.
        epsilon    : Suavizado para evitar división por cero.

    Returns:
        Diccionario con DPA por clase y DPA promedio.
    """
    results = {}
    dpa_list = []

    T_pred = float(preds.numel())
    T_gt   = float(targets.numel())

    for c in range(num_classes):
        P_c_pred = float((preds   == c).sum().item())
        P_c_gt   = float((targets == c).sum().item())

        ratio_pred = P_c_pred / (T_pred + epsilon)
        ratio_gt   = P_c_gt   / (T_gt   + epsilon)

        dpa_c = 1.0 - abs(ratio_pred - ratio_gt)
        results[f"DPA_{config.CLASS_NAMES[c]}"] = dpa_c
        dpa_list.append(dpa_c)

    results["mean_DPA"] = float(np.mean(dpa_list))
    return results


# ============================================================
# 5. FUNCIÓN PRINCIPAL: CALCULAR TODAS LAS MÉTRICAS
# ============================================================

def compute_all_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    """
    Calcula todas las métricas de evaluación a partir de los logits del modelo.

    Args:
        logits  : Tensor [B, C, H, W] — salida del modelo sin activación.
        targets : Tensor [B, H, W]    — máscaras ground truth con índices de clase.

    Returns:
        Diccionario con todas las métricas calculadas.
    """
    preds = logits_to_preds(logits)

    metrics = {}
    metrics["pixel_accuracy"] = pixel_accuracy(preds, targets)
    metrics.update(iou_score(preds, targets))
    metrics.update(dice_score(preds, targets))
    metrics.update(dpa_score(preds, targets))

    return metrics
