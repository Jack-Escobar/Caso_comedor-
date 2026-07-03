"""
roboflow_download.py — Descarga del Dataset desde Roboflow
Conecta con tu proyecto de Roboflow y descarga el dataset aumentado.
Estimación de Desperdicio Alimentario — Comedor UNCP

Instrucciones PREVIAS en Roboflow (interfaz web):
    1. Sube tus imágenes originales al proyecto en roboflow.com
    2. Anota las imágenes con la herramienta de polígonos:
       - Clase 0 "Fondo"  → charola, cubiertos, fondo
       - Clase 1 "Comida" → sobras de comida
    3. En "Generate", configura el aumento de datos (ver sección de configuración)
    4. Exporta en formato "PNG Masks" (segmentación semántica)
    5. Copia tu API Key desde roboflow.com/settings → API Keys

Configuración de Aumento en Roboflow (recomendada):
    - Flip horizontal: ✓
    - Flip vertical: ✓
    - Rotación: ±15°
    - Brillo: -20% a +20%
    - Exposición: -15% a +15%
    - Ruido: hasta 2%
    - Recorte: 0% a 15%
    - Factor multiplicador: 3x (300 imágenes → ~900 aumentadas)

Uso:
    python roboflow_download.py
"""

import os
import shutil
from pathlib import Path

from roboflow import Roboflow

import config


# ============================================================
# CONFIGURACIÓN
# ============================================================

# ⚠️ Rellena estos valores en config.py o directamente aquí:
API_KEY   = config.ROBOFLOW_API_KEY
WORKSPACE = config.ROBOFLOW_WORKSPACE
PROJECT   = config.ROBOFLOW_PROJECT
VERSION   = config.ROBOFLOW_VERSION

# Formato de exportación para proyectos de segmentación de instancias
EXPORT_FORMAT = "coco"

# Directorio temporal de descarga
DOWNLOAD_DIR = os.path.join(config.BASE_DIR, "_roboflow_download")


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def download_dataset():
    """
    Descarga el dataset en formato COCO desde Roboflow y construye las máscaras
    PNG de segmentación semántica a partir de los polígonos, organizándolo todo en:
        dataset/train/images/  dataset/train/masks/
        dataset/val/images/    dataset/val/masks/
        dataset/test/images/   dataset/test/masks/
    """
    import json
    import cv2
    import numpy as np

    # Validar configuración
    if not API_KEY or not WORKSPACE or not PROJECT:
        print("=" * 65)
        print("  [!] CONFIGURACIÓN INCOMPLETA")
        print("=" * 65)
        print("  Las credenciales de Roboflow no están configuradas.")
        print()
        print("  1. Copia el archivo de ejemplo:")
        print("       cp .env.example .env")
        print()
        print("  2. Edita .env y rellena los valores:")
        print("       ROBOFLOW_API_KEY   = 'tu_clave_de_api'")
        print("       ROBOFLOW_WORKSPACE = 'tu_workspace'")
        print("       ROBOFLOW_PROJECT   = 'tu_proyecto'")
        print("       ROBOFLOW_VERSION   = <número_de_versión>")
        print()
        print("  Obtén tu API Key en: roboflow.com → Configuración → API Keys")
        print("=" * 65)
        return

    print(f"[Roboflow] Conectando a workspace '{WORKSPACE}', "
          f"proyecto '{PROJECT}', versión {VERSION}...")

    # ---- Conexión a Roboflow ----
    rf      = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    version = project.version(VERSION)

    # ---- Descarga ----
    print(f"[Roboflow] Descargando en formato: {EXPORT_FORMAT}")
    dataset = version.download(
        model_format=EXPORT_FORMAT,
        location=DOWNLOAD_DIR,
        overwrite=True,
    )

    roboflow_root = Path(DOWNLOAD_DIR)
    print(f"[Roboflow] Dataset descargado en: {roboflow_root}")

    # ---- Reorganizar y Convertir en estructura del proyecto ----
    # Roboflow descarga en: _roboflow_download/train/, valid/, test/
    split_map = {
        "train" : (config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR, "train"),
        "valid" : (config.VAL_IMG_DIR,   config.VAL_MASK_DIR,   "valid"),
        "test"  : (config.TEST_IMG_DIR,  config.TEST_MASK_DIR,  "test"),
    }

    total_copied = {"images": 0, "masks": 0}

    for rf_split, (img_dst, mask_dst, split_name) in split_map.items():
        split_dir = roboflow_root / rf_split
        json_path = split_dir / "_annotations.coco.json"

        if not json_path.exists():
            # A veces Roboflow lo descarga en subcarpetas o tiene otro nombre
            print(f"  [!] No se encontró el archivo de anotaciones COCO en {json_path}. Saltando split '{rf_split}'.")
            continue

        print(f"\n  [Split: {split_name}] Procesando y convirtiendo anotaciones COCO...")
        
        with open(json_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        # Mapear IDs de categorías de COCO a índices de clase de config.CLASS_NAMES
        coco_id_to_class_idx = {}
        print("  [COCO] Categorías detectadas:")
        for cat in coco_data.get("categories", []):
            name = cat["name"].strip().lower()
            cat_id = cat["id"]
            found = False
            # Intentar coincidencia de nombre
            for idx, target_name in enumerate(config.CLASS_NAMES):
                target = target_name.strip().lower()
                if target in name or name in target:
                    coco_id_to_class_idx[cat_id] = idx
                    print(f"    - COCO '{cat['name']}' (ID: {cat_id}) -> Clase '{target_name}' (Index: {idx})")
                    found = True
                    break
            if not found:
                print(f"    - [!] COCO '{cat['name']}' (ID: {cat_id}) no coincide. Se ignorará.")

        # Agrupar anotaciones por imagen para acceso rápido
        img_annotations = {}
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id not in img_annotations:
                img_annotations[img_id] = []
            img_annotations[img_id].append(ann)

        # Crear directorios de destino
        Path(img_dst).mkdir(parents=True, exist_ok=True)
        Path(mask_dst).mkdir(parents=True, exist_ok=True)

        n_img = 0
        n_msk = 0

        # Procesar cada imagen
        for img_info in coco_data.get("images", []):
            img_id = img_info["id"]
            file_name = img_info["file_name"]
            height = img_info["height"]
            width = img_info["width"]

            # Crear una máscara vacía (llena de 0s, que representa la clase por defecto o fondo)
            mask = np.zeros((height, width), dtype=np.uint8)

            # Dibujar los polígonos correspondientes a esta imagen en la máscara
            if img_id in img_annotations:
                for ann in img_annotations[img_id]:
                    cat_id = ann["category_id"]
                    if cat_id not in coco_id_to_class_idx:
                        continue
                    class_idx = coco_id_to_class_idx[cat_id]

                    segmentation = ann.get("segmentation", [])
                    if isinstance(segmentation, list):
                        for poly in segmentation:
                            if len(poly) >= 6:  # Al menos 3 puntos (x, y)
                                pts = np.array(poly, dtype=np.int32).reshape((-1, 2))
                                # Rellenar el polígono en la máscara con el índice de clase correspondiente
                                cv2.fillPoly(mask, [pts], class_idx)

            # Guardar la máscara en formato PNG (en escala de grises con valores 0, 1, 2, 3...)
            mask_filename = os.path.splitext(file_name)[0] + ".png"
            mask_path = Path(mask_dst) / mask_filename
            cv2.imwrite(str(mask_path), mask)
            n_msk += 1

            # Copiar la imagen original al directorio de imágenes del proyecto
            src_img_path = split_dir / file_name
            dst_img_path = Path(img_dst) / file_name
            if src_img_path.exists():
                shutil.copy2(src_img_path, dst_img_path)
                n_img += 1

        total_copied["images"] += n_img
        total_copied["masks"]  += n_msk
        print(f"  [{rf_split}] Procesados {n_img} imágenes y {n_msk} máscaras.")

    print(f"\n[OK] Dataset listo y convertido:")
    print(f"     Total imágenes : {total_copied['images']}")
    print(f"     Total máscaras : {total_copied['masks']}")
    print(f"\n[Siguiente paso] Ejecuta: python train.py")


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    download_dataset()
