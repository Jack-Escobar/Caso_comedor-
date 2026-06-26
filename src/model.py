"""
src/model.py — Arquitectura Smaller U-Net con Encoder MobileNetV2 Preentrenado
Utiliza la librería segmentation-models-pytorch (smp).
Estimación de Desperdicio Alimentario — Comedor UNCP
"""

import sys
from pathlib import Path

# Asegurar que la raíz del proyecto esté en sys.path para importar config
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

import config


# ============================================================
# SMALLER U-NET CON ENCODER MOBILENETV2
# ============================================================

def build_model(
    encoder_name: str    = config.ENCODER_NAME,
    encoder_weights: str = config.ENCODER_WEIGHTS,
    num_classes: int     = config.NUM_CLASSES,
    decoder_channels: tuple = config.DECODER_CHANNELS,
) -> nn.Module:
    """
    Construye la arquitectura Smaller U-Net usando MobileNetV2 como encoder
    preentrenado con pesos de ImageNet.

    El decodificador usa menos canales que el U-Net estándar
    (DECODER_CHANNELS = (128, 64, 32, 16) en lugar de (256, 128, 64, 32, 16))
    para reducir parámetros y adaptarse a 6GB de VRAM.

    Diagrama de flujo::

        Imagen [B, 3, 256, 256]
            └─► MobileNetV2 Encoder (congelado parcialmente)
                └─► Bottleneck
                    └─► Decoder (canales reducidos + skip connections)
                        └─► Cabeza de Segmentación [B, num_classes, 256, 256]

    Args:
        encoder_name    : Nombre del encoder (default: \"mobilenet_v2\").
        encoder_weights : Pesos preentrenados (default: \"imagenet\").
        num_classes     : Número de clases (default: 4).
        decoder_channels: Tupla con canales del decoder (versión reducida).

    Returns:
        model (nn.Module): Modelo U-Net listo para entrenar.
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        decoder_channels=decoder_channels,
        in_channels=3,
        classes=num_classes,
        activation=None,  # Sin activación final (se aplica en la loss)
    )
    return model


def freeze_encoder(model: nn.Module, freeze: bool = True):
    """
    Congela o descongela los pesos del encoder.

    Estrategia recomendada:
        1. Entrenar con encoder congelado (10-15 épocas) → solo el decoder aprende.
        2. Descongelar encoder para fine-tuning (épocas restantes).

    Args:
        model  : El modelo U-Net.
        freeze : Si True, congela el encoder; si False, lo descongela.
    """
    for param in model.encoder.parameters():
        param.requires_grad = not freeze

    estado = "CONGELADO" if freeze else "DESCONGELADO"
    n_params = sum(p.numel() for p in model.encoder.parameters())
    print(f"[Encoder] {estado} — {n_params:,} parámetros del encoder MobileNetV2")


def get_model_summary(model: nn.Module):
    """Imprime un resumen del número de parámetros del modelo."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable

    print("=" * 50)
    print("  RESUMEN DEL MODELO: Smaller U-Net + MobileNetV2")
    print("=" * 50)
    print(f"  Parámetros totales     : {total:>12,}")
    print(f"  Parámetros entrenables : {trainable:>12,}")
    print(f"  Parámetros congelados  : {frozen:>12,}")
    print("=" * 50)


# ============================================================
# FUNCIÓN DE PÉRDIDA COMBINADA
# ============================================================

class CombinedLoss(nn.Module):
    """
    Pérdida combinada: CrossEntropyLoss + DiceLoss.

    CrossEntropy → buena para clasificación pixel-a-pixel.
    DiceLoss     → ayuda cuando hay desbalance de clases (más comida vs. fondo).

    Args:
        ce_weight   : Peso para CrossEntropy (default: 0.5).
        dice_weight : Peso para DiceLoss (default: 0.5).
        class_weights: Tensor de pesos por clase para manejar desbalance.
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: list = config.CLASS_WEIGHTS,
    ):
        super().__init__()
        self.ce_weight   = ce_weight
        self.dice_weight = dice_weight

        weights = torch.tensor(class_weights, dtype=torch.float)
        self.ce_loss   = nn.CrossEntropyLoss(weight=weights)
        self.dice_loss = smp.losses.DiceLoss(
            mode="multiclass",
            classes=list(range(config.NUM_CLASSES)),
            from_logits=True,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            logits  : Salida del modelo [B, num_classes, H, W] (sin softmax).
            targets : Máscaras ground truth [B, H, W] con valores enteros.
        """
        # Mover pesos a mismo dispositivo que los logits
        self.ce_loss.weight = self.ce_loss.weight.to(logits.device)

        loss_ce   = self.ce_loss(logits, targets)
        loss_dice = self.dice_loss(logits, targets)
        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


# ============================================================
# TEST RÁPIDO DEL MODELO
# ============================================================

if __name__ == "__main__":
    print("Construyendo modelo Smaller U-Net + MobileNetV2...")
    model = build_model()

    device     = config.DEVICE
    batch_size = 2
    x = torch.randn(batch_size, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH).to(device)
    model = model.to(device)

    with torch.no_grad():
        out = model(x)

    print(f"Entrada : {x.shape}   → [B, 3, {config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}]")
    print(f"Salida  : {out.shape} → [B, {config.NUM_CLASSES}, {config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}]")

    assert out.shape == (batch_size, config.NUM_CLASSES,
                         config.IMAGE_HEIGHT, config.IMAGE_WIDTH), \
        "❌ La forma de salida del modelo no coincide con lo esperado."

    print("✅ Verificación de forma de salida: CORRECTA")
    get_model_summary(model)
