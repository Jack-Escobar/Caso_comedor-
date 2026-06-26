"""
src/dataset.py — Dataset personalizado PyTorch
Carga imágenes RGB y sus máscaras de segmentación semántica.
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Asegurar que la raíz del proyecto esté en sys.path para importar config
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config


# ============================================================
# TRANSFORMACIONES
# ============================================================

def get_train_transforms():
    """
    Transformaciones aplicadas durante el entrenamiento.
    Incluye aumentación geométrica y de color básica.
    La aumentación principal (más agresiva) se realiza en Roboflow
    antes de exportar el dataset.
    """
    return A.Compose([
        A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.4),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=10,
                             sat_shift_limit=20,
                             val_shift_limit=10, p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=config.MEAN, std=config.STD),
        ToTensorV2(),
    ])


def get_val_transforms():
    """Transformaciones para validación y test (sin aumentación)."""
    return A.Compose([
        A.Resize(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        A.Normalize(mean=config.MEAN, std=config.STD),
        ToTensorV2(),
    ])


# ============================================================
# CLASE DATASET
# ============================================================

class FoodWasteDataset(Dataset):
    """
    Dataset de segmentación para charolas del comedor UNCP.

    Estructura esperada de carpetas::

        images/ → imágenes RGB en formato PNG o JPG
        masks/  → máscaras en escala de grises PNG
                  Valor de píxel 0 → charola
                  Valor de píxel 1 → comida
                  Valor de píxel 2 → plato
                  Valor de píxel 3 → vaso

    Args:
        img_dir  (str): Ruta a la carpeta de imágenes.
        mask_dir (str): Ruta a la carpeta de máscaras.
        transform: Transformaciones de albumentations.
    """

    VALID_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

    def __init__(self, img_dir: str, mask_dir: str, transform=None):
        self.img_dir   = img_dir
        self.mask_dir  = mask_dir
        self.transform = transform

        # Listar imágenes con extensión válida y ordenar para reproducibilidad
        self.images = sorted([
            f for f in os.listdir(img_dir)
            if os.path.splitext(f)[1].lower() in self.VALID_EXT
        ])

        if len(self.images) == 0:
            raise RuntimeError(
                f"No se encontraron imágenes en: {img_dir}\n"
                "Verifica que el dataset esté colocado correctamente."
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        img_name  = self.images[idx]
        base_name = os.path.splitext(img_name)[0]

        # Cargar imagen RGB
        img_path = os.path.join(self.img_dir, img_name)
        image = np.array(Image.open(img_path).convert("RGB"))

        # Buscar máscara con cualquier extensión válida
        mask = self._load_mask(base_name)

        # Binarizar si es necesario (máscara binaria con valores 0/255)
        if config.NUM_CLASSES == 2 and mask.max() > 1:
            mask = (mask > 127).astype(np.uint8)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]   # Tensor [3, H, W]
            mask  = augmented["mask"]    # Tensor [H, W]

        # Asegurar que la máscara sea LongTensor para CrossEntropyLoss
        mask = mask.long()

        return image, mask

    def _load_mask(self, base_name: str):
        """Intenta cargar la máscara con diferentes extensiones."""
        for ext in self.VALID_EXT:
            mask_path = os.path.join(self.mask_dir, base_name + ext)
            if os.path.exists(mask_path):
                return np.array(Image.open(mask_path).convert("L"))

        raise FileNotFoundError(
            f"No se encontró máscara para '{base_name}' en: {self.mask_dir}\n"
            "Verifica que cada imagen tenga su máscara con el mismo nombre."
        )


# ============================================================
# FUNCIÓN AUXILIAR PARA CREAR LOS DATALOADERS
# ============================================================

def get_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool = config.PIN_MEMORY,
):
    """
    Crea y devuelve los DataLoaders de entrenamiento, validación y test.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    train_dataset = FoodWasteDataset(
        config.TRAIN_IMG_DIR,
        config.TRAIN_MASK_DIR,
        transform=get_train_transforms(),
    )
    val_dataset = FoodWasteDataset(
        config.VAL_IMG_DIR,
        config.VAL_MASK_DIR,
        transform=get_val_transforms(),
    )
    test_dataset = FoodWasteDataset(
        config.TEST_IMG_DIR,
        config.TEST_MASK_DIR,
        transform=get_val_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"[Dataset] Train: {len(train_dataset)} | "
          f"Val: {len(val_dataset)} | "
          f"Test: {len(test_dataset)} imágenes")

    return train_loader, val_loader, test_loader
