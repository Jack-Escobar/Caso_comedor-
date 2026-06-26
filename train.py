"""
train.py — Bucle de Entrenamiento Principal
Entrena el Smaller U-Net con MobileNetV2 y registra las 4 métricas.
Estimación de Desperdicio Alimentario — Comedor UNCP

Uso:
    python train.py
    python train.py --resume          (retomar desde checkpoint)
    python train.py --overfit_test    (verificación de un solo batch)
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.optim as optim
from tqdm import tqdm

# Asegurar que la raíz del proyecto esté en sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from src.dataset import get_dataloaders
from src.model import build_model, freeze_encoder, get_model_summary, CombinedLoss
from src.metrics import compute_all_metrics
from src.utils import (
    set_seed,
    save_checkpoint,
    load_checkpoint,
    MetricsLogger,
    visualize_predictions,
    plot_training_curves,
)


# ============================================================
# FASE DE ENTRENAMIENTO (una época)
# ============================================================

def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    device: str,
    epoch: int,
) -> Dict[str, float]:
    """
    Ejecuta una época completa de entrenamiento.

    Returns:
        Diccionario con métricas promedio de la época.
    """
    model.train()

    running_loss  = 0.0
    all_metrics   = {
        "pixel_accuracy": 0.0,
        "mIoU"          : 0.0,
        "mean_Dice"      : 0.0,
        "mean_DPA"       : 0.0,
    }
    n_batches = len(loader)

    pbar = tqdm(loader, desc=f"[Train] Época {epoch}", leave=False,
                unit="batch", colour="green")

    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        # Forward pass
        optimizer.zero_grad()
        logits = model(images)

        # Pérdida
        loss = criterion(logits, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Acumular pérdida
        running_loss += loss.item()

        # Calcular métricas (sin gradientes)
        with torch.no_grad():
            batch_metrics = compute_all_metrics(logits.detach(), masks)
            for k in all_metrics:
                all_metrics[k] += batch_metrics.get(k, 0.0)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "PA"  : f"{batch_metrics['pixel_accuracy']:.3f}",
        })

    # Promediar sobre todos los batches
    epoch_metrics = {"loss": running_loss / n_batches}
    for k, v in all_metrics.items():
        epoch_metrics[k] = v / n_batches

    return epoch_metrics


# ============================================================
# FASE DE VALIDACIÓN (una época)
# ============================================================

@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    device: str,
    epoch: int,
    save_visuals: bool = True,
) -> Dict[str, float]:
    """
    Ejecuta una época de validación.

    Returns:
        Diccionario con métricas promedio de validación.
    """
    model.eval()

    running_loss = 0.0
    all_metrics  = {
        "pixel_accuracy": 0.0,
        "mIoU"          : 0.0,
        "mean_Dice"      : 0.0,
        "mean_DPA"       : 0.0,
    }
    n_batches        = len(loader)
    saved_batch      = None  # Para guardar visualización del primer batch

    pbar = tqdm(loader, desc=f"[Val]   Época {epoch}", leave=False,
                unit="batch", colour="blue")

    for i, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, masks)

        running_loss += loss.item()
        batch_metrics = compute_all_metrics(logits, masks)

        for k in all_metrics:
            all_metrics[k] += batch_metrics.get(k, 0.0)

        if i == 0 and save_visuals:
            saved_batch = (images.cpu(), masks.cpu(), logits.cpu())

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mIoU": f"{batch_metrics['mIoU']:.3f}",
        })

    # Guardar visualización del primer batch de validación
    if save_visuals and saved_batch is not None and epoch % 5 == 0:
        imgs, mks, lgs = saved_batch
        visualize_predictions(imgs, mks, lgs, epoch=epoch, phase="val")

    # Promediar
    epoch_metrics = {"loss": running_loss / n_batches}
    for k, v in all_metrics.items():
        epoch_metrics[k] = v / n_batches

    return epoch_metrics


# ============================================================
# TEST DE OVERFIT EN UN BATCH
# ============================================================

def overfit_single_batch(device: str):
    """
    Intenta hacer overfit sobre un único batch para verificar que el modelo
    y la pérdida funcionan correctamente.
    Si la pérdida baja significativamente, el flujo es correcto.
    """
    print("\n" + "=" * 60)
    print("  TEST: Overfit de un único batch")
    print("  (Verifica que el modelo puede aprender)")
    print("=" * 60)

    from src.dataset import FoodWasteDataset, get_train_transforms
    from torch.utils.data import DataLoader

    # Usar datos de entrenamiento
    train_ds = FoodWasteDataset(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        transform=get_train_transforms(),
    )
    single_loader = DataLoader(train_ds, batch_size=min(4, len(train_ds)),
                               shuffle=False)
    images, masks = next(iter(single_loader))
    images = images.to(device)
    masks  = masks.to(device)

    model     = build_model().to(device)
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print(f"Batch: imágenes={images.shape}, máscaras={masks.shape}")
    print(f"Clases únicas en máscara: {masks.unique().tolist()}")
    print()

    model.train()
    for step in range(50):
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        if (step + 1) % 10 == 0:
            print(f"  Paso {step+1:3d}/50 — Pérdida: {loss.item():.5f}")

    print()
    if loss.item() < 0.5:
        print("[OK] El modelo CONVERGE correctamente en el batch de prueba.")
    else:
        print("[!] La perdida no bajo lo suficiente. "
              "Revisa el dataset y las mascaras.")
    print("=" * 60 + "\n")


# ============================================================
# BUCLE PRINCIPAL DE ENTRENAMIENTO
# ============================================================

def train(resume: bool = False):
    """
    Ejecuta el entrenamiento completo con:
        - Encoder congelado (primeras 15 épocas)
        - Fine-tuning completo (épocas restantes)
        - Early stopping
        - Guardado del mejor modelo por mIoU
    """
    set_seed(config.SEED)
    device = config.DEVICE
    print(f"\n[Dispositivo] Entrenando en: {device.upper()}")

    # ---- Dataset ----
    train_loader, val_loader, _ = get_dataloaders()

    # ---- Modelo ----
    model = build_model().to(device)
    get_model_summary(model)

    # ---- Pérdida y Optimizador ----
    criterion = CombinedLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",            # Maximizar mIoU
        factor=config.LR_FACTOR,
        patience=config.LR_PATIENCE,
    )

    # ---- Logger ----
    logger = MetricsLogger("training_log.csv")

    # ---- Retomar entrenamiento ----
    start_epoch = 1
    if resume:
        start_epoch = load_checkpoint(model, optimizer) + 1
        print(f"[Resume] Continuando desde época {start_epoch}")

    # ---- Estrategia de congelación ----
    FREEZE_EPOCHS = 15
    freeze_encoder(model, freeze=True)

    best_miou         = 0.0
    patience_counter  = 0

    print(f"\n[Entrenamiento] Inicio — {config.NUM_EPOCHS} épocas totales")
    print(f"  Épocas con encoder congelado: {FREEZE_EPOCHS}")
    print(f"  Épocas de fine-tuning: {config.NUM_EPOCHS - FREEZE_EPOCHS}")
    print("-" * 60)

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):

        # Descongelar encoder después de FREEZE_EPOCHS
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n[Fine-tuning] Descongelando encoder en época {epoch}")
            freeze_encoder(model, freeze=False)
            # Reiniciar optimizador con LR más bajo para fine-tuning
            optimizer = optim.AdamW(
                model.parameters(),
                lr=config.LEARNING_RATE * 0.1,
                weight_decay=config.WEIGHT_DECAY,
            )

        t0 = time.time()

        # ---- Entrenamiento ----
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # ---- Validación ----
        val_metrics = validate_one_epoch(
            model, val_loader, criterion, device, epoch,
            save_visuals=True,
        )

        elapsed = time.time() - t0

        # ---- Log ----
        logger.log(epoch, "train", train_metrics)
        logger.log(epoch, "val",   val_metrics)

        # ---- Scheduler ----
        scheduler.step(val_metrics["mIoU"])

        # ---- Reporte por consola ----
        print(
            f"Epoca [{epoch:03d}/{config.NUM_EPOCHS}] "
            f"({elapsed:.1f}s) | "
            f"Train -> loss: {train_metrics['loss']:.4f} | "
            f"Val -> loss: {val_metrics['loss']:.4f} | "
            f"PA: {val_metrics['pixel_accuracy']:.4f} | "
            f"mIoU: {val_metrics['mIoU']:.4f} | "
            f"Dice: {val_metrics['mean_Dice']:.4f} | "
            f"DPA: {val_metrics['mean_DPA']:.4f}"
        )

        # ---- Guardar mejor modelo ----
        if val_metrics["mIoU"] > best_miou:
            best_miou        = val_metrics["mIoU"]
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_metrics,
                            filename="best_model.pth")
            print(f"  [*] Nuevo mejor mIoU: {best_miou:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n[Early Stopping] Sin mejora durante "
                      f"{config.EARLY_STOPPING_PATIENCE} épocas. "
                      f"Entrenamiento detenido.")
                break

    # ---- Guardar checkpoint final ----
    save_checkpoint(model, optimizer, epoch, val_metrics,
                    filename="last_model.pth")

    # ---- Gráficas de entrenamiento ----
    plot_training_curves(logger.get_path())

    print(f"\n[Fin] Mejor mIoU en validación: {best_miou:.4f}")
    print(f"[Fin] Checkpoints guardados en: {config.CHECKPOINTS_DIR}")
    print(f"[Fin] Logs en: {logger.get_path()}")


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrenamiento Smaller U-Net — Comedor UNCP"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Retomar entrenamiento desde el último checkpoint.",
    )
    parser.add_argument(
        "--overfit_test",
        action="store_true",
        help="Ejecutar prueba de overfit en un único batch y salir.",
    )
    args = parser.parse_args()

    if args.overfit_test:
        overfit_single_batch(config.DEVICE)
    else:
        train(resume=args.resume)
