"""
evaluate.py — Evaluación Final sobre el Conjunto de Prueba
Carga el mejor checkpoint y reporta todas las métricas.
Estimación de Desperdicio Alimentario — Comedor UNCP

Uso:
    python evaluate.py
    python evaluate.py --checkpoint last_model.pth
"""

import argparse
import os
import sys
import json
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Asegurar que la raíz del proyecto esté en sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.dataset import get_dataloaders
from src.model import build_model, CombinedLoss
from src.metrics import compute_all_metrics, logits_to_preds, dpa_score, iou_score, dice_score, pixel_accuracy
from src.utils import load_checkpoint, visualize_predictions, mask_to_rgb, denormalize


RESIDUE_DENOMINATOR = (
    "porcentaje sobre todos los pixeles de la mascara evaluada "
    "(imagen completa redimensionada a 256x256); no representa gramos ni kilogramos"
)


def get_food_class_indices(
    class_names: list[str] | None = None,
    food_classes: list[str] | None = None,
) -> list[int]:
    """
    Devuelve los indices de las clases consideradas residuo alimentario.

    En v2 corresponde a arroz, papa, pollo y salsa. La metrica es area visual
    relativa a la mascara evaluada, no masa real.
    """
    class_names = class_names or config.CLASS_NAMES
    food_classes = food_classes or config.FOOD_CLASSES
    food_set = {name.lower() for name in food_classes}

    indices = [
        idx
        for idx, name in enumerate(class_names)
        if name.lower() in food_set
    ]
    if not indices:
        raise ValueError("No se encontraron clases de alimento configuradas.")
    return indices


def compute_visual_residue_pct(mask: torch.Tensor, food_indices: list[int]) -> float:
    """
    Calcula la proporcion visual residual como porcentaje de pixeles.

    Denominador: todos los pixeles de la mascara recibida. Si se requiere una
    region de interes de bandeja/plato, debe aplicarse antes de llamar a esta
    funcion.
    """
    total_pixels = mask.numel()
    if total_pixels == 0:
        return 0.0

    food_mask = torch.zeros_like(mask, dtype=torch.bool)
    for idx in food_indices:
        food_mask |= (mask == idx)

    return food_mask.sum().item() / total_pixels * 100


# ============================================================
# EVALUACIÓN SOBRE EL CONJUNTO TEST
# ============================================================

@torch.no_grad()
def evaluate(checkpoint_filename: str = "best_model.pth"):
    """
    Carga el modelo desde un checkpoint y evalúa en el conjunto test.

    Reporta:
        - Pixel Accuracy global
        - IoU por clase + mIoU
        - Dice por clase + Dice promedio
        - DPA por clase + DPA promedio
        - Porcentaje de área de desperdicio estimado vs. real

    Guarda:
        - Reporte JSON en config.RESULTS_DIR
        - Visualizaciones de predicciones del test set
    """
    device = config.DEVICE
    print(f"\n[Evaluación] Dispositivo: {device.upper()}")

    # ---- Dataset ----
    _, _, test_loader = get_dataloaders()

    # ---- Modelo ----
    model = build_model().to(device)
    load_checkpoint(model, filename=checkpoint_filename, device=device)
    model.eval()

    # ---- Acumuladores ----
    criterion = CombinedLoss()

    total_loss  = 0.0
    total_pa    = 0.0
    total_miou  = 0.0
    total_dice  = 0.0
    total_dpa   = 0.0

    # Acumuladores por clase
    per_class_iou  = np.zeros(config.NUM_CLASSES)
    per_class_dice = np.zeros(config.NUM_CLASSES)
    per_class_dpa  = np.zeros(config.NUM_CLASSES)

    # Para estimar desperdicio (porcentaje de área de comida)
    food_indices = get_food_class_indices()
    waste_pct_preds = []   # % visual predicho de residuo alimentario
    waste_pct_gts   = []   # % visual real de residuo alimentario

    n_batches = len(test_loader)
    vis_done  = False

    pbar = tqdm(test_loader, desc="[Test] Evaluando", unit="batch", colour="cyan")

    for i, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, masks)
        preds  = logits_to_preds(logits)

        # --- Métricas del batch ---
        batch_metrics = compute_all_metrics(logits, masks)
        total_loss  += loss.item()
        total_pa    += batch_metrics["pixel_accuracy"]
        total_miou  += batch_metrics["mIoU"]
        total_dice  += batch_metrics["mean_Dice"]
        total_dpa   += batch_metrics["mean_DPA"]

        # Acumular métricas por clase
        for c in range(config.NUM_CLASSES):
            per_class_iou[c]  += batch_metrics.get(
                f"iou_{config.CLASS_NAMES[c]}", 0.0)
            per_class_dice[c] += batch_metrics.get(
                f"dice_{config.CLASS_NAMES[c]}", 0.0)
            per_class_dpa[c]  += batch_metrics.get(
                f"DPA_{config.CLASS_NAMES[c]}", 0.0)

        # --- Estimación del porcentaje de desperdicio ---
        pred_food_pct = compute_visual_residue_pct(preds, food_indices)
        gt_food_pct   = compute_visual_residue_pct(masks, food_indices)
        waste_pct_preds.append(pred_food_pct)
        waste_pct_gts.append(gt_food_pct)

        # Guardar visualización del primer batch
        if not vis_done:
            visualize_predictions(
                images.cpu(), masks.cpu(), logits.cpu(),
                epoch=0, phase="test", n_samples=min(4, images.shape[0])
            )
            vis_done = True

        pbar.set_postfix({
            "mIoU": f"{batch_metrics['mIoU']:.3f}",
            "DPA" : f"{batch_metrics['mean_DPA']:.3f}",
        })

    # ---- Promediar métricas ----
    results = {
        "loss"          : total_loss  / n_batches,
        "pixel_accuracy": total_pa    / n_batches,
        "mIoU"          : total_miou  / n_batches,
        "mean_Dice"     : total_dice  / n_batches,
        "mean_DPA"      : total_dpa   / n_batches,
    }

    for c in range(config.NUM_CLASSES):
        name = config.CLASS_NAMES[c]
        results[f"iou_{name}"]  = per_class_iou[c]  / n_batches
        results[f"dice_{name}"] = per_class_dice[c] / n_batches
        results[f"DPA_{name}"]  = per_class_dpa[c]  / n_batches

    # ---- Estimación de desperdicio ----
    mean_waste_pred = float(np.mean(waste_pct_preds))
    mean_waste_gt   = float(np.mean(waste_pct_gts))
    waste_error     = abs(mean_waste_pred - mean_waste_gt)

    results["waste_pct_predicted"] = mean_waste_pred
    results["waste_pct_ground_truth"] = mean_waste_gt
    results["waste_pct_error_pp"]  = waste_error  # error en puntos porcentuales
    results["residue_denominator"] = RESIDUE_DENOMINATOR
    results["food_class_indices"] = food_indices
    results["food_class_names"] = [config.CLASS_NAMES[i] for i in food_indices]

    # ---- Imprimir reporte ----
    print("\n" + "=" * 65)
    print("  REPORTE FINAL — CONJUNTO TEST")
    print("=" * 65)
    print(f"  {'Pérdida':<35}: {results['loss']:.5f}")
    print(f"  {'Pixel Accuracy':<35}: {results['pixel_accuracy']:.4f}  ({results['pixel_accuracy']*100:.2f}%)")
    print()
    print("  — Métricas por Clase (IoU) —")
    for c in range(config.NUM_CLASSES):
        name = config.CLASS_NAMES[c]
        print(f"  {'IoU — ' + name:<35}: {results[f'iou_{name}']:.4f}")
    print(f"  {'mIoU (promedio)':<35}: {results['mIoU']:.4f}")
    print()
    print("  — Métricas por Clase (Dice) —")
    for c in range(config.NUM_CLASSES):
        name = config.CLASS_NAMES[c]
        print(f"  {'Dice — ' + name:<35}: {results[f'dice_{name}']:.4f}")
    print(f"  {'Dice promedio':<35}: {results['mean_Dice']:.4f}")
    print()
    print("  — Métricas por Clase (DPA) —")
    for c in range(config.NUM_CLASSES):
        name = config.CLASS_NAMES[c]
        print(f"  {'DPA — ' + name:<35}: {results[f'DPA_{name}']:.4f}")
    print(f"  {'DPA promedio':<35}: {results['mean_DPA']:.4f}")
    print()
    print("  — Estimación de Desperdicio Alimentario —")
    print(f"  {'% Área Comida Predicha (prom.)':<35}: {mean_waste_pred:.2f}%")
    print(f"  {'% Área Comida Real (prom.)':<35}: {mean_waste_gt:.2f}%")
    print(f"  {'Error absoluto (pp)':<35}: {waste_error:.2f} puntos porcentuales")
    print("=" * 65)

    # ---- Guardar JSON ----
    json_path = os.path.join(config.RESULTS_DIR, "test_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n[Reporte] Guardado en: {json_path}")

    # ---- Gráfica de dispersión: estimación vs. real ----
    _plot_waste_scatter(waste_pct_preds, waste_pct_gts)

    return results


# ============================================================
# GRÁFICA DISPERSIÓN: % ESTIMADO VS % REAL DE COMIDA
# ============================================================

def _plot_waste_scatter(preds: list, gts: list):
    """
    Gráfica de dispersión que muestra la correlación entre el porcentaje
    de área de comida predicho y el real (por batch).
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(gts, preds, alpha=0.6, edgecolors="k",
               linewidths=0.5, s=60, color="#E87C3E", label="Batches")

    lims = [0, 100]
    ax.plot(lims, lims, "r--", alpha=0.6, linewidth=2, label="Predicción perfecta")

    corr = np.corrcoef(gts, preds)[0, 1] if len(gts) > 1 else 0.0
    ax.set_xlabel("% Real de Comida (ground truth)", fontsize=12)
    ax.set_ylabel("% Predicho de Comida", fontsize=12)
    ax.set_title(
        f"Estimación de Desperdicio Alimentario\n"
        f"Correlación r = {corr:.3f}",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(lims); ax.set_ylim(lims)

    out = os.path.join(config.RESULTS_DIR, "waste_estimation_scatter.png")
    plt.savefig(out, bbox_inches="tight", dpi=120)
    print(f"[Gráfica] Dispersión guardada en: {out}")
    plt.close(fig)


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluación del modelo Smaller U-Net — Comedor UNCP"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pth",
        help="Nombre del archivo de checkpoint a cargar (en checkpoints/).",
    )
    args = parser.parse_args()
    evaluate(checkpoint_filename=args.checkpoint)
