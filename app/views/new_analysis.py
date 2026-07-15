from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

import config
from app.data import PredictionCsvRepository
from app.data.schema import NO_RESIDUE_CLASS
from app.detector import TrayDetector, TrayState
from app.inference import load_model, mask_to_rgb, run_inference


OTHER_OPTION = getattr(config, "OTHER_OPTION_LABEL", "Otro")
FOOD_CLASSES = ("arroz", "papa", "pollo", "salsa")
NEUTRAL_MENU_VALUES = {"", "No registrado", "desconocido", "legacy"}
SOURCE_UPLOAD = "subir_imagen"
SOURCE_CAMERA_INPUT = "camera_input"
SOURCE_OPENCV_MANUAL = "opencv_manual"
SOURCE_OPENCV_AUTO = "opencv_auto"
SOURCE_OPENCV_CONTINUOUS = "opencv_continuous"
SOURCE_LABELS = {
    SOURCE_UPLOAD: "Subir imagen",
    SOURCE_CAMERA_INPUT: "Tomar fotografia",
    SOURCE_OPENCV_MANUAL: "Camara OpenCV - captura manual",
    SOURCE_OPENCV_AUTO: "Camara OpenCV - captura automatica",
    SOURCE_OPENCV_CONTINUOUS: "Camara OpenCV - inferencia continua",
}
STATE_PREFIX = "new_analysis_"
RESULT_STATE_KEYS = (
    f"{STATE_PREFIX}result",
    f"{STATE_PREFIX}image_signature",
    f"{STATE_PREFIX}saved_record_id",
    f"{STATE_PREFIX}saved_signature",
    f"{STATE_PREFIX}error",
)


class AnalysisValidationError(ValueError):
    """Raised when the Nuevo Analisis context or result cannot be saved."""


@dataclass(frozen=True)
class AnalysisContext:
    menu: str
    turno: str
    observaciones: str


def normalize_spaces(value: Any) -> str:
    return " ".join(str(value or "").split())


def resolve_menu(selection: Any, other_text: Any = "") -> str:
    selected = normalize_spaces(selection)
    if selected == OTHER_OPTION:
        selected = normalize_spaces(other_text)
    if not selected or selected == OTHER_OPTION:
        raise AnalysisValidationError("Ingrese un menu valido antes de guardar.")
    return selected


def resolve_turno(selection: Any, other_text: Any = "", turnos: list[str] | None = None) -> str:
    allowed = list(turnos or config.TURNOS)
    selected = normalize_spaces(selection)
    if selected == OTHER_OPTION:
        selected = normalize_spaces(other_text)
        if not selected or selected == OTHER_OPTION:
            raise AnalysisValidationError("Ingrese el turno cuando seleccione Otro.")
        return selected
    if selected not in allowed:
        raise AnalysisValidationError("Seleccione un turno configurado.")
    return selected


def validate_observaciones(value: Any, max_len: int | None = None) -> str:
    text = str(value or "").strip()
    limit = max_len or config.OBSERVACIONES_MAX_LEN
    if len(text) > limit:
        raise AnalysisValidationError(f"Las observaciones no deben superar {limit} caracteres.")
    return text


def build_context(
    menu_selection: Any,
    menu_other: Any,
    turno_selection: Any,
    turno_other: Any,
    observaciones: Any,
) -> AnalysisContext:
    return AnalysisContext(
        menu=resolve_menu(menu_selection, menu_other),
        turno=resolve_turno(turno_selection, turno_other),
        observaciones=validate_observaciones(observaciones),
    )


def get_registered_menu_options(repository: PredictionCsvRepository) -> list[str]:
    try:
        rows = repository.read_records()
    except Exception:
        rows = []
    menus = sorted(
        {
            normalize_spaces(row.get("menu", ""))
            for row in rows
            if normalize_spaces(row.get("menu", "")) not in NEUTRAL_MENU_VALUES
        }
    )
    return [*menus, OTHER_OPTION] if menus else [OTHER_OPTION]


def image_signature(pil_image: Image.Image) -> str:
    rgb = pil_image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(str(rgb.size).encode("utf-8"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def make_image_id(source: str, signature: str) -> str:
    safe_source = normalize_spaces(source).replace(" ", "_") or "imagen"
    return f"{safe_source}-{signature[:12]}"


def _coerce_percent(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisValidationError(f"{field} debe ser numerico.") from exc
    if not math.isfinite(number):
        raise AnalysisValidationError(f"{field} no puede ser NaN ni infinito.")
    if number < 0 or number > 100:
        raise AnalysisValidationError(f"{field} debe estar entre 0 y 100.")
    return number


def validate_stats(stats: dict[str, Any]) -> None:
    if not isinstance(stats, dict):
        raise AnalysisValidationError("No existe una prediccion valida.")
    _coerce_percent(stats.get("pct_comida", 0), "residuo_visual_total_pct")
    for class_name in ("fondo", *FOOD_CLASSES):
        class_stats = stats.get(class_name, {})
        _coerce_percent(class_stats.get("pct_total", 0), f"{class_name}_pct")


def predominant_food_from_stats(stats: dict[str, Any]) -> str:
    validate_stats(stats)
    values = {
        name: _coerce_percent(stats.get(name, {}).get("pct_total", 0), f"{name}_pct")
        for name in FOOD_CLASSES
    }
    if all(value == 0 for value in values.values()):
        return NO_RESIDUE_CLASS
    return max(values, key=values.get)


def result_signature(result: dict[str, Any]) -> str:
    stats = result.get("stats", {})
    payload = {
        "source": result.get("source", ""),
        "checkpoint": result.get("checkpoint", ""),
        "image_id": result.get("image_id", ""),
        "pct_comida": stats.get("pct_comida", 0),
        "classes": {
            name: stats.get(name, {}).get("pct_total", 0)
            for name in ("fondo", *FOOD_CLASSES)
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def clear_result_state(state: dict[str, Any]) -> None:
    for key in RESULT_STATE_KEYS:
        state.pop(key, None)


def reset_analysis_state(state: dict[str, Any] | None = None) -> None:
    target = state if state is not None else st.session_state
    for key in list(target.keys()):
        if str(key).startswith(STATE_PREFIX):
            target.pop(key, None)


def update_source_state(state: dict[str, Any], source: str) -> None:
    previous = state.get(f"{STATE_PREFIX}source")
    if previous != source:
        clear_result_state(state)
    state[f"{STATE_PREFIX}source"] = source


def store_result(
    state: dict[str, Any],
    *,
    pil_image: Image.Image,
    pred_mask: np.ndarray,
    mask_rgb: np.ndarray,
    overlay: np.ndarray,
    stats: dict[str, Any],
    source: str,
    checkpoint: str,
) -> dict[str, Any]:
    validate_stats(stats)
    signature = image_signature(pil_image)
    result = {
        "image": np.array(
            pil_image.convert("RGB").resize(
                (config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
                Image.BILINEAR,
            )
        ),
        "mask": mask_rgb,
        "overlay": overlay,
        "stats": stats,
        "source": source,
        "checkpoint": checkpoint,
        "image_id": make_image_id(source, signature),
    }
    state[f"{STATE_PREFIX}result"] = result
    state[f"{STATE_PREFIX}image_signature"] = signature
    state.pop(f"{STATE_PREFIX}saved_record_id", None)
    state.pop(f"{STATE_PREFIX}saved_signature", None)
    state.pop(f"{STATE_PREFIX}error", None)
    return result


def save_result_once(
    repository: PredictionCsvRepository,
    state: dict[str, Any],
    context: AnalysisContext,
    meta: dict[str, Any],
) -> tuple[str, bool]:
    result = state.get(f"{STATE_PREFIX}result")
    if not result:
        raise AnalysisValidationError("Ejecute la inferencia antes de guardar.")
    validate_stats(result["stats"])
    signature = result_signature(result)
    if (
        state.get(f"{STATE_PREFIX}saved_record_id")
        and state.get(f"{STATE_PREFIX}saved_signature") == signature
    ):
        return str(state[f"{STATE_PREFIX}saved_record_id"]), False

    row = repository.append_prediction(
        stats=result["stats"],
        meta=meta,
        checkpoint=result.get("checkpoint", ""),
        menu=context.menu,
        turno=context.turno,
        fuente_imagen=result.get("source", "desconocido"),
        imagen_id=result.get("image_id", ""),
        observaciones=context.observaciones,
    )
    state[f"{STATE_PREFIX}saved_record_id"] = row["id"]
    state[f"{STATE_PREFIX}saved_signature"] = signature
    return row["id"], True


def run_inference_safely(
    pil_image: Image.Image,
    checkpoint: str,
    meta: dict[str, Any],
    *,
    load_model_fn: Callable[[str, int], Any] = load_model,
    run_inference_fn: Callable[[Any, Image.Image, dict[str, Any]], tuple[np.ndarray, np.ndarray, dict[str, Any]]] = run_inference,
    mask_to_rgb_fn: Callable[[np.ndarray, list], np.ndarray] = mask_to_rgb,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        model = load_model_fn(checkpoint, meta["num_classes"])
        pred_mask, overlay, stats = run_inference_fn(model, pil_image, meta)
        return {
            "pred_mask": pred_mask,
            "mask_rgb": mask_to_rgb_fn(pred_mask, meta["colors"]),
            "overlay": overlay,
            "stats": stats,
        }, None
    except Exception as exc:
        return None, f"No se pudo ejecutar la inferencia: {exc}"


def _render_metric_card(label: str, value: str, unit: str, color: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value" style="color:{color}">{value}</div>
            <div class="unit">{unit}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_result(result: dict[str, Any], meta: dict[str, Any]) -> None:
    stats = result["stats"]
    pct_total = _coerce_percent(stats.get("pct_comida", 0), "residuo_visual_total_pct")
    dominant = predominant_food_from_stats(stats)
    color_badge = "#ea580c" if pct_total > 50 else ("#eab308" if pct_total > 20 else "#22c55e")

    st.markdown("### Paso 4: Resultado")
    st.info(
        "Las cifras son proporciones visuales estimadas sobre la imagen evaluada "
        f"({config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}). No representan gramos, kilogramos ni masa real."
    )

    c_total, c_dom, c_ckpt = st.columns(3)
    with c_total:
        _render_metric_card("Residuo visual total", f"{pct_total:.1f}", "% de area visual", color_badge)
    with c_dom:
        _render_metric_card("Clase predominante", dominant, "entre alimentos", "#60a5fa")
    with c_ckpt:
        _render_metric_card("Checkpoint", result.get("checkpoint", ""), "modelo activo", "#a78bfa")

    class_names = meta["class_names"]
    class_cols = st.columns(len(class_names))
    for idx, (name, color) in enumerate(zip(class_names, meta["colors"])):
        pct = _coerce_percent(stats.get(name, {}).get("pct_total", 0), f"{name}_pct")
        with class_cols[idx]:
            _render_metric_card(name, f"{pct:.1f}", "% del area visual", f"rgb({color[0]},{color[1]},{color[2]})")

    img_col, mask_col, overlay_col = st.columns(3)
    with img_col:
        st.markdown("**Imagen evaluada**")
        st.image(result["image"], use_container_width=True)
    with mask_col:
        st.markdown("**Mascara segmentada**")
        st.image(result["mask"], use_container_width=True)
    with overlay_col:
        st.markdown("**Superposicion**")
        st.image(result["overlay"], use_container_width=True)

    with st.expander("Detalle de pixeles por clase"):
        df = pd.DataFrame(
            [
                {
                    "Clase": name,
                    "Pixeles": stats.get(name, {}).get("pixels", 0),
                    "Area visual estimada": f"{stats.get(name, {}).get('pct_total', 0):.2f}%",
                    "Tipo": "Alimento" if name in meta["food_classes"] else "Referencia",
                }
                for name in class_names
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


def _process_and_store_image(pil_image: Image.Image, source: str, checkpoint: str, meta: dict[str, Any]) -> None:
    with st.spinner("Ejecutando inferencia..."):
        output, error = run_inference_safely(pil_image, checkpoint, meta)
    if error:
        st.session_state[f"{STATE_PREFIX}error"] = error
        st.error(error)
        return
    store_result(
        st.session_state,
        pil_image=pil_image,
        pred_mask=output["pred_mask"],
        mask_rgb=output["mask_rgb"],
        overlay=output["overlay"],
        stats=output["stats"],
        source=source,
        checkpoint=checkpoint,
    )


def _render_upload(checkpoint: str, meta: dict[str, Any]) -> None:
    uploaded = st.file_uploader(
        "Seleccione una imagen de la charola",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"{STATE_PREFIX}upload",
    )
    if not uploaded:
        st.caption("Suba una imagen para habilitar el procesamiento.")
        return

    pil_image = Image.open(uploaded).convert("RGB")
    signature = image_signature(pil_image)
    if st.session_state.get(f"{STATE_PREFIX}image_signature") not in (None, signature):
        clear_result_state(st.session_state)
    st.image(pil_image, caption="Imagen seleccionada", use_container_width=True)
    if st.button("Ejecutar analisis", key=f"{STATE_PREFIX}process_upload"):
        _process_and_store_image(pil_image, SOURCE_UPLOAD, checkpoint, meta)


def _render_camera_input(checkpoint: str, meta: dict[str, Any]) -> None:
    photo = st.camera_input("Capture la fotografia de la charola", key=f"{STATE_PREFIX}camera_input")
    if not photo:
        st.caption("Tome una fotografia para habilitar el procesamiento.")
        return

    pil_image = Image.open(photo).convert("RGB")
    signature = image_signature(pil_image)
    if st.session_state.get(f"{STATE_PREFIX}image_signature") not in (None, signature):
        clear_result_state(st.session_state)
    if st.button("Ejecutar analisis", key=f"{STATE_PREFIX}process_camera_input"):
        _process_and_store_image(pil_image, SOURCE_CAMERA_INPUT, checkpoint, meta)


def _render_opencv_manual(camera_index: int, checkpoint: str, meta: dict[str, Any]) -> None:
    """Modo manual: vista previa en vivo hasta que el usuario presiona Capturar."""
    import cv2

    active = st.toggle("Encender camara (vista previa)", key=f"{STATE_PREFIX}manual_toggle")
    
    if not active:
        st.caption("Active la camara para ver la vista previa antes de capturar.")
        return

    # El boton debe renderizarse ANTES y FUERA del bucle infinito para no generar DuplicateElementKey
    capture_clicked = st.button("Tomar captura", key=f"{STATE_PREFIX}manual_capture_btn")
    frame_placeholder = st.empty()

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"No se pudo abrir la camara con indice {camera_index}.")
        return

    # Si se hizo clic en capturar, tomamos el frame, cerramos la camara y procesamos.
    # (Al hacer clic, Streamlit hace rerun, por lo que entra aqui directamente)
    if capture_clicked:
        ret, frame = cap.read()
        cap.release()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _process_and_store_image(Image.fromarray(rgb), SOURCE_OPENCV_MANUAL, checkpoint, meta)
        else:
            st.warning("No se pudo leer un frame.")
        return

    # Bucle infinito para vista previa
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning("No se pudo leer un frame.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_container_width=True)
    finally:
        cap.release()


def _render_opencv_continuous(camera_index: int, checkpoint: str, meta: dict[str, Any]) -> None:
    """Modo continuo: inferencia del modelo sobre cada frame como video en tiempo real."""
    import cv2

    active = st.toggle("Iniciar inferencia de video", key=f"{STATE_PREFIX}continuous_toggle")
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

    if not active:
        frame_placeholder.caption("Active el video para iniciar la inferencia continua frame a frame.")
        return

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"No se pudo abrir la camara con indice {camera_index}.")
        return

    try:
        model_obj = None
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning("No se pudo leer un frame.")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            output, error = run_inference_safely(pil_img, checkpoint, meta)
            frame_count += 1
            if error:
                status_placeholder.error(error)
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)
            else:
                col1, col2 = frame_placeholder.columns(2)
                col1.image(rgb, caption="Frame en vivo", use_container_width=True)
                col2.image(output["overlay"], caption="Segmentacion", use_container_width=True)
                pct = output["stats"].get("pct_comida", 0)
                status_placeholder.caption(f"Frame #{frame_count} — Residuo visual: {pct:.1f}%")
    finally:
        cap.release()


def _render_opencv_auto(
    camera_index: int,
    checkpoint: str,
    meta: dict[str, Any],
    repository: "PredictionCsvRepository | None" = None,
    context: "AnalysisContext | None" = None,
    detector_config: dict[str, Any] | None = None,
) -> None:
    """Modo automatico manos libres: detecta, captura, guarda en CSV y reinicia el ciclo."""
    import cv2
    from pathlib import Path

    if context is None:
        st.error("Seleccione un Menu y Turno validos antes de iniciar la captura automatica (son obligatorios para el guardado automatico).")
        return

    if repository is None:
        repository = PredictionCsvRepository(Path(config.PREDICTIONS_LOG_CSV))

    detector_config = detector_config or {}
    detector = TrayDetector(
        hsv_lower=detector_config.get("hsv_lower", config.TRAY_HSV_LOWER),
        hsv_upper=detector_config.get("hsv_upper", config.TRAY_HSV_UPPER),
        motion_threshold=detector_config.get("motion_threshold", config.TRAY_MOTION_THRESHOLD),
        min_area_pct=detector_config.get("min_area_pct", config.TRAY_MIN_AREA_PCT),
        stable_frames_required=detector_config.get("stable_frames_required", config.TRAY_STABLE_FRAMES_REQUIRED),
        absent_frames_required=detector_config.get("absent_frames_required", config.TRAY_ABSENT_FRAMES_REQUIRED),
        aspect_expected=detector_config.get("aspect_expected", config.TRAY_EXPECTED_ASPECT),
        aspect_tol=detector_config.get("aspect_tol", config.TRAY_ASPECT_TOL),
    )

    active = st.toggle("Iniciar escaner automatico", key=f"{STATE_PREFIX}auto_toggle")
    preview_ph = st.empty()
    status_ph = st.empty()
    result_ph = st.empty()
    counter_ph = st.empty()

    if not active:
        preview_ph.caption("Active el escaner para iniciar la deteccion automatica de charolas.")
        return

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"No se pudo abrir la camara con indice {camera_index}.")
        return

    tray_state = TrayState.WAITING
    captures_done = 0
    absent_frames = 0
    absent_required = detector_config.get("absent_frames_required", config.TRAY_ABSENT_FRAMES_REQUIRED)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                status_ph.warning("No se pudo leer el frame de la camara.")
                break

            _tray_present, capture_ready, annotated = detector.process_frame(frame, tray_state)
            preview_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            counter_ph.caption(f"Registros guardados en esta sesion: {captures_done}")

            # ── Estado WAITING / STABILIZING ──
            if tray_state in (TrayState.WAITING, TrayState.STABILIZING):
                status_ph.info("Esperando charola estable...")
                if capture_ready:
                    # Capturar, inferir y guardar silenciosamente
                    clean_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(clean_rgb)
                    output, error = run_inference_safely(pil_img, checkpoint, meta)
                    if error:
                        status_ph.error(f"Error en inferencia: {error}")
                    else:
                        sig = image_signature(pil_img)
                        img_id = make_image_id(SOURCE_OPENCV_AUTO, sig)
                        try:
                            row = repository.append_prediction(
                                stats=output["stats"],
                                meta=meta,
                                checkpoint=checkpoint,
                                menu=context.menu,
                                turno=context.turno,
                                fuente_imagen=SOURCE_OPENCV_AUTO,
                                imagen_id=img_id,
                                observaciones=context.observaciones,
                            )
                            captures_done += 1
                            pct = output["stats"].get("pct_comida", 0)
                            result_ph.success(f"✓ Registro #{captures_done} guardado — ID: {row['id']} | Residuo: {pct:.1f}%")
                        except Exception as exc:
                            result_ph.error(f"No se pudo guardar: {exc}")
                    tray_state = TrayState.REMOVING
                    absent_frames = 0
                    detector.reset()

            # ── Estado REMOVING — esperar a que retiren la charola ──
            elif tray_state == TrayState.REMOVING:
                status_ph.warning("✓ Capturado — Retire la charola para continuar...")
                if not _tray_present:
                    absent_frames += 1
                else:
                    absent_frames = 0
                if absent_frames >= absent_required:
                    tray_state = TrayState.WAITING
                    absent_frames = 0
                    result_ph.empty()
                    status_ph.info("Charola retirada — listo para la siguiente.")
    finally:
        cap.release()


def _render_confirmation(repository: PredictionCsvRepository, context: AnalysisContext | None, meta: dict[str, Any]) -> None:
    result = st.session_state.get(f"{STATE_PREFIX}result")
    if not result:
        return
    st.markdown("### Paso 5: Confirmacion")
    if context is None:
        st.warning("Complete menu y turno para habilitar el guardado.")
        return

    st.write(
        {
            "menu": context.menu,
            "turno": context.turno,
            "fuente_imagen": result.get("source"),
            "checkpoint": result.get("checkpoint"),
            "clase_predominante": predominant_food_from_stats(result["stats"]),
            "residuo_visual_total_pct": result["stats"].get("pct_comida", 0),
        }
    )
    already_saved = bool(st.session_state.get(f"{STATE_PREFIX}saved_record_id"))
    if st.button("Guardar analisis", disabled=already_saved, key=f"{STATE_PREFIX}save"):
        try:
            record_id, created = save_result_once(repository, st.session_state, context, meta)
        except Exception as exc:
            st.error(f"No se pudo guardar el analisis: {exc}")
            return
        if created:
            st.success(f"Analisis guardado. ID: {record_id}")
        else:
            st.info(f"Este resultado ya estaba guardado. ID: {record_id}")
    elif already_saved:
        st.success(f"Analisis guardado. ID: {st.session_state[f'{STATE_PREFIX}saved_record_id']}")


def render_new_analysis(
    selected_ckpt: str,
    meta: dict[str, Any],
    detector_config: dict[str, Any] | None = None,
) -> None:
    repository = PredictionCsvRepository(Path(config.PREDICTIONS_LOG_CSV))

    st.markdown("## Nuevo Analisis")
    st.caption("Flujo operativo: contexto, captura, inferencia, revision y guardado confirmado.")

    if st.button("Reiniciar analisis", key=f"{STATE_PREFIX}reset"):
        reset_analysis_state()
        st.rerun()

    st.markdown("### Paso 1: Datos de contexto")
    menu_options = get_registered_menu_options(repository)
    col_menu, col_turno = st.columns(2)
    with col_menu:
        menu_selection = st.selectbox("Menu", menu_options, key=f"{STATE_PREFIX}menu_selection")
        menu_other = ""
        if menu_selection == OTHER_OPTION:
            menu_other = st.text_input("Especifique menu", key=f"{STATE_PREFIX}menu_other")
    with col_turno:
        turno_selection = st.selectbox("Turno", config.TURNOS, key=f"{STATE_PREFIX}turno_selection")
        turno_other = ""
        if turno_selection == OTHER_OPTION:
            turno_other = st.text_input("Especifique turno", key=f"{STATE_PREFIX}turno_other")
    observaciones = st.text_area(
        "Observaciones",
        max_chars=config.OBSERVACIONES_MAX_LEN,
        key=f"{STATE_PREFIX}observaciones",
        placeholder="Opcional",
    )

    context = None
    try:
        context = build_context(menu_selection, menu_other, turno_selection, turno_other, observaciones)
    except AnalysisValidationError as exc:
        st.warning(str(exc))

    st.markdown("### Paso 2: Captura o seleccion")
    source_group = st.radio(
        "Fuente de imagen",
        options=[SOURCE_UPLOAD, SOURCE_CAMERA_INPUT, "opencv"],
        format_func=lambda value: {
            SOURCE_UPLOAD: "Subir imagen",
            SOURCE_CAMERA_INPUT: "Tomar fotografia",
            "opencv": "Camara OpenCV local",
        }[value],
        horizontal=True,
        key=f"{STATE_PREFIX}source_group",
    )

    camera_index = 0
    source = source_group
    if source_group == "opencv":
        st.warning("La camara OpenCV solo funciona en la computadora donde se ejecuta Streamlit.")
        cam_col, mode_col = st.columns([1, 2])
        with cam_col:
            camera_index = st.number_input("Indice de camara", min_value=0, max_value=3, value=0, step=1)
        with mode_col:
            source = st.radio(
                "Modo OpenCV",
                options=[SOURCE_OPENCV_MANUAL, SOURCE_OPENCV_AUTO, SOURCE_OPENCV_CONTINUOUS],
                format_func=lambda value: SOURCE_LABELS[value],
                horizontal=True,
                key=f"{STATE_PREFIX}opencv_mode",
            )
    update_source_state(st.session_state, source)

    st.markdown("### Paso 3: Procesamiento")
    st.caption(f"Checkpoint operativo: {selected_ckpt}")
    if source == SOURCE_UPLOAD:
        _render_upload(selected_ckpt, meta)
    elif source == SOURCE_CAMERA_INPUT:
        _render_camera_input(selected_ckpt, meta)
    elif source == SOURCE_OPENCV_AUTO:
        _render_opencv_auto(int(camera_index), selected_ckpt, meta, repository, context, detector_config)
    elif source == SOURCE_OPENCV_MANUAL:
        _render_opencv_manual(int(camera_index), selected_ckpt, meta)
    elif source == SOURCE_OPENCV_CONTINUOUS:
        _render_opencv_continuous(int(camera_index), selected_ckpt, meta)

    error = st.session_state.get(f"{STATE_PREFIX}error")
    if error:
        st.error(error)

    result = st.session_state.get(f"{STATE_PREFIX}result")
    if result:
        _render_result(result, meta)
    _render_confirmation(repository, context, meta)
