"""
app/detector.py — Detector Automático de Charola (OpenCV)
Estimación de Desperdicio Alimentario — Comedor UNCP

Detecta si la charola rectangular está completamente dentro del campo de la
cámara cenital y si lleva suficientes frames consecutivos sin movimiento para
considerarse estable y lista para captura.

Todos los umbrales son parámetros del constructor para permitir calibración
en tiempo real desde la interfaz de Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


# ============================================================
# TIPOS DE ESTADO
# ============================================================

class TrayState:
    WAITING    = "esperando"        # Esperando que entre la charola
    STABILIZING = "estabilizando"   # Charola detectada, esperando quietud
    READY      = "lista"            # Estable: dispara captura
    RESULT     = "resultado"        # Mostrando resultados post-inferencia
    REMOVING   = "retirando"        # Detectando retirada de la charola


# ============================================================
# CLASE PRINCIPAL
# ============================================================

@dataclass
class TrayDetector:
    """
    Detector de charola rectangular para cámara cenital fija.

    Parámetros
    ----------
    hsv_lower : list[int]
        Límite inferior del rango de color HSV de la charola (H, S, V).
    hsv_upper : list[int]
        Límite superior del rango de color HSV de la charola (H, S, V).
    motion_threshold : int
        Número de píxeles que deben cambiar entre frames para considerar
        que hay movimiento significativo.
    min_area_pct : float
        Fracción mínima del área del frame que debe cubrir el contorno de
        la charola para considerarla «presente» (0.0 – 1.0).
    stable_frames_required : int
        Frames consecutivos sin movimiento con charola detectada necesarios
        para confirmar que está lista para captura.
    absent_frames_required : int
        Frames consecutivos sin charola necesarios para confirmar que fue
        retirada y reiniciar el ciclo.
    aspect_expected : float
        Relación de aspecto esperada de la charola (ancho / alto).
    aspect_tol : float
        Tolerancia (±) sobre la relación de aspecto esperada.
    """

    hsv_lower             : list = field(default_factory=lambda: [0,   0,  60])
    hsv_upper             : list = field(default_factory=lambda: [180, 50, 210])
    motion_threshold      : int  = 1500
    min_area_pct          : float = 0.30
    stable_frames_required: int  = 18
    absent_frames_required: int  = 20
    aspect_expected       : float = 1.40
    aspect_tol            : float = 0.40

    # ── Estado interno (no es parámetro del constructor) ──
    _prev_gray       : Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _stable_count    : int                  = field(default=0,    init=False, repr=False)
    _absent_count    : int                  = field(default=0,    init=False, repr=False)

    # ── Paleta de colores de retroalimentación visual ──
    _COLOR_RED    = (60,  60,  220)   # BGR — sin charola
    _COLOR_YELLOW = (30, 200,  220)   # BGR — detectada, esperando quietud
    _COLOR_GREEN  = (50, 200,   80)   # BGR — lista para captura
    _COLOR_BLUE   = (200, 130,  50)   # BGR — esperando retiro

    # ------------------------------------------------------------------ #
    # API PÚBLICA                                                          #
    # ------------------------------------------------------------------ #

    def process_frame(
        self,
        frame_bgr : np.ndarray,
        state     : str,
    ) -> Tuple[bool, bool, np.ndarray]:
        """
        Analiza un frame BGR de OpenCV y actualiza los contadores internos.

        Parámetros
        ----------
        frame_bgr : np.ndarray
            Frame BGR crudo de la cámara.
        state : str
            Estado actual de la máquina de estados de la aplicación
            (TrayState.*).

        Retorna
        -------
        tray_present : bool
            True si el detector identifica un rectángulo de charola en
            el frame.
        capture_ready : bool
            True cuando la charola lleva ``stable_frames_required`` frames
            estables y es el momento de capturar.
        frame_annotated : np.ndarray
            Copia del frame con guías visuales y texto de estado dibujados.
        """
        annotated = frame_bgr.copy()
        h, w = frame_bgr.shape[:2]
        total_area = h * w

        # 1. Movimiento
        motion_px = self._detect_motion(frame_bgr)
        is_moving = motion_px > self.motion_threshold

        # 2. Presencia y contorno de la charola
        tray_present, bbox = self._detect_tray(frame_bgr, total_area)

        # 3. Actualización de contadores según estado
        capture_ready = False

        if state in (TrayState.WAITING, TrayState.STABILIZING):
            if tray_present and not is_moving:
                self._stable_count += 1
                self._absent_count  = 0
            else:
                self._stable_count  = 0
                self._absent_count  = 0

            if self._stable_count >= self.stable_frames_required:
                capture_ready       = True
                self._stable_count  = 0

        elif state in (TrayState.RESULT, TrayState.REMOVING):
            if not tray_present:
                self._absent_count += 1
                self._stable_count  = 0
            else:
                self._absent_count  = 0

        # 4. Anotación visual
        self._draw_overlay(annotated, tray_present, is_moving, bbox,
                           state, self._stable_count, motion_px)

        return tray_present, capture_ready, annotated

    def reset(self) -> None:
        """Reinicia los contadores internos (llamar al cambiar de ciclo)."""
        self._stable_count = 0
        self._absent_count = 0
        self._prev_gray    = None

    @property
    def absent_count(self) -> int:
        return self._absent_count

    # ------------------------------------------------------------------ #
    # LÓGICA INTERNA                                                       #
    # ------------------------------------------------------------------ #

    def _detect_motion(self, frame_bgr: np.ndarray) -> int:
        """
        Compara el frame actual con el anterior en escala de grises con un
        suavizado Gaussiano para reducir el ruido de la cámara.

        Retorna el número de píxeles que cambiaron significativamente.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return 0

        diff    = cv2.absdiff(self._prev_gray, gray)
        _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        changed = int(np.sum(mask > 0))

        self._prev_gray = gray
        return changed

    def _detect_tray(
        self,
        frame_bgr : np.ndarray,
        total_area: int,
    ) -> Tuple[bool, Optional[tuple]]:
        """
        Detecta el contorno rectangular más grande en el frame y verifica
        si corresponde a la charola con el color configurado.

        Estrategia (dos pasos):
        1. Máscara por color HSV → si el área coloreada es suficiente,
           procesa sus contornos.
        2. Fallback con Canny + contornos sobre toda la imagen en caso de
           que la máscara HSV no capture bien la charola (p.ej. reflejos).

        Retorna (tray_detected, bounding_rect_tuple | None).
        """
        # --- Paso 1: máscara de color ---
        hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lo   = np.array(self.hsv_lower, dtype=np.uint8)
        hi   = np.array(self.hsv_upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)

        # Morfología para limpiar ruido de la máscara
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

        color_area = int(np.sum(mask > 0))

        # --- Paso 2: fallback con Canny ---
        # Usamos Canny si la máscara de color cubre menos del 15 % del frame
        if color_area < 0.15 * total_area:
            gray    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray    = cv2.GaussianBlur(gray, (5, 5), 0)
            edges   = cv2.Canny(gray, 30, 100)
            edges   = cv2.dilate(edges, kernel, iterations=1)
            mask    = edges

        # --- Encontrar contornos ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, None

        # Seleccionar el contorno de mayor área
        largest = max(contours, key=cv2.contourArea)
        cont_area = cv2.contourArea(largest)

        # ① Verificar área mínima
        if cont_area < self.min_area_pct * total_area:
            return False, None

        # ② Verificar que sea aproximadamente rectangular (4 vértices)
        peri    = cv2.arcLength(largest, True)
        approx  = cv2.approxPolyDP(largest, 0.04 * peri, True)

        # Aceptar entre 4 y 6 vértices (tolerancia para perspectivas)
        if not (4 <= len(approx) <= 6):
            return False, None

        # ③ Verificar relación de aspecto mediante bounding rect rotado
        rect       = cv2.minAreaRect(largest)
        _, (rw, rh), _ = rect
        if rh == 0 or rw == 0:
            return False, None

        aspect = max(rw, rh) / min(rw, rh)
        if abs(aspect - self.aspect_expected) > self.aspect_tol:
            return False, None

        # Bounding rect estándar para anotación
        x, y, bw, bh = cv2.boundingRect(largest)
        return True, (x, y, bw, bh)

    # ------------------------------------------------------------------ #
    # VISUALIZACIÓN                                                        #
    # ------------------------------------------------------------------ #

    def _draw_overlay(
        self,
        img         : np.ndarray,
        tray_present: bool,
        is_moving   : bool,
        bbox        : Optional[tuple],
        state       : str,
        stable_count: int,
        motion_px   : int,
    ) -> None:
        """Dibuja guías visuales, estado textual y progreso en el frame."""
        h, w = img.shape[:2]

        # ── Selección de color y mensaje según estado ──
        if state in (TrayState.RESULT, TrayState.REMOVING):
            color   = self._COLOR_BLUE
            mensaje = "✓ Resultados listos — retire la charola para continuar"
            sub_msg = ""

        elif tray_present and not is_moving:
            pct     = min(stable_count / max(self.stable_frames_required, 1), 1.0)
            color   = self._COLOR_YELLOW if pct < 1.0 else self._COLOR_GREEN
            mensaje = "Charola detectada — mantenga quieto" if pct < 1.0 else "¡Capturando!"
            sub_msg = f"Estabilidad: {int(pct * 100)}%"

        elif tray_present and is_moving:
            color   = self._COLOR_YELLOW
            mensaje = "Charola detectada — espere a que se detenga"
            sub_msg = f"Movimiento: {motion_px} px"

        else:
            color   = self._COLOR_RED
            mensaje = "Coloque la charola dentro del recuadro"
            sub_msg = ""

        # ── Rectángulo guía centrado ──
        margin  = 30
        gx1, gy1 = margin, margin
        gx2, gy2 = w - margin, h - margin
        cv2.rectangle(img, (gx1, gy1), (gx2, gy2), color, 2)

        # Marcas en esquinas
        corner_len = 20
        corners = [(gx1, gy1), (gx2, gy1), (gx1, gy2), (gx2, gy2)]
        offsets = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
        for (cx, cy), (ox, oy) in zip(corners, offsets):
            cv2.line(img, (cx, cy), (cx + ox * corner_len, cy), color, 3)
            cv2.line(img, (cx, cy), (cx, cy + oy * corner_len), color, 3)

        # ── Contorno de la charola si fue detectado ──
        if bbox is not None:
            x, y, bw, bh = bbox
            cv2.rectangle(img, (x, y), (x + bw, y + bh), self._COLOR_GREEN, 2)

        # ── Fondo semitransparente para texto (parte superior) ──
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

        # ── Texto principal ──
        font    = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, mensaje, (12, 30), font, 0.65, color, 2, cv2.LINE_AA)

        # ── Subtexto ──
        if sub_msg:
            cv2.putText(img, sub_msg, (12, 50), font, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)

        # ── Barra de progreso de estabilidad ──
        if state in (TrayState.WAITING, TrayState.STABILIZING) and tray_present and not is_moving:
            pct     = min(stable_count / max(self.stable_frames_required, 1), 1.0)
            bar_w   = w - 2 * margin
            filled  = int(bar_w * pct)
            bar_y   = h - 20
            cv2.rectangle(img, (margin, bar_y), (margin + bar_w, bar_y + 8),
                          (50, 50, 50), -1)
            cv2.rectangle(img, (margin, bar_y), (margin + filled, bar_y + 8),
                          color, -1)
