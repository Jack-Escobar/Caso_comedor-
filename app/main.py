"""
app/main.py — Interfaz Web Streamlit
Smaller U-Net · Estimación de Desperdicio Alimentario — Comedor UNCP
Soporta múltiples modelos con distintas clases de segmentación mediante
metadatos JSON asociados a cada checkpoint.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ── Path al directorio raíz del proyecto ──
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from app.inference import (
    list_checkpoints,
    load_metadata,
    load_model,
    run_inference,
    mask_to_rgb,
)
from app.detector import TrayDetector, TrayState
from app.data import PredictionCsvRepository

# ============================================================
# CONFIGURACIÓN DE PÁGINA
# ============================================================
st.set_page_config(
    page_title="Comedor UNCP — Análisis de Desperdicio Alimentario",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS PERSONALIZADO
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0f1117; }

    .hero {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1b2a 50%, #162032 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .hero h1 {
        font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #4fc3f7, #a78bfa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin: 0 0 0.4rem 0;
    }
    .hero p { color: #94a3b8; font-size: 0.95rem; margin: 0; }

    .metric-card {
        background: linear-gradient(135deg, #1e2340, #151929);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px; padding: 1.2rem 1.5rem;
        text-align: center; box-shadow: 0 4px 16px rgba(0,0,0,0.3);
        margin-bottom: 1rem;
    }
    .metric-card .label {
        font-size: 0.75rem; color: #64748b;
        text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.4rem;
    }
    .metric-card .value { font-size: 2rem; font-weight: 700; color: #f1f5f9; }
    .metric-card .unit  { font-size: 0.85rem; color: #94a3b8; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0; padding: 0.5rem 1.2rem; font-weight: 500;
    }
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(100,160,255,0.3);
        border-radius: 12px; background: rgba(30,35,60,0.4); padding: 1rem;
    }
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def _rgb_css(color: list) -> str:
    return f"rgb({color[0]},{color[1]},{color[2]})"


def _resolve(rel_path: str) -> str:
    """Convierte una ruta relativa al BASE_DIR en ruta absoluta."""
    return os.path.join(config.BASE_DIR, rel_path.replace("/", os.sep))


def _save_prediction(stats: dict, meta: dict) -> None:
    """
    Persiste los resultados de una inferencia en el CSV histórico.
    Crea el archivo con cabeceras si no existe.
    """
    repository = PredictionCsvRepository(config.PREDICTIONS_LOG_CSV)
    repository.append_prediction(
        stats=stats,
        meta=meta,
        checkpoint=globals().get("selected_ckpt", ""),
        fuente_imagen="opencv_auto",
        observaciones="Registro generado desde captura automatica",
    )
    return

    csv_path = config.PREDICTIONS_LOG_CSV
    file_exists = os.path.exists(csv_path)

    class_names = meta["class_names"]
    fieldnames  = ["fecha_hora", "modelo"] + class_names + ["total_comida_pct"]

    row = {
        "fecha_hora"       : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modelo"           : meta.get("model_name", "—"),
        "total_comida_pct" : round(stats.get("pct_comida", 0.0), 2),
    }
    for name in class_names:
        row[name] = round(stats.get(name, {}).get("pct_total", 0.0), 2)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _render_auto_result(
    container,
    stats_a: dict,
    meta: dict,
    frame_rgb: np.ndarray | None,
    mask_rgb: np.ndarray | None,
    overlay_rgb: np.ndarray | None,
) -> None:
    """Muestra el resultado de una captura automática en el placeholder dado."""
    pct_a = stats_a.get("pct_comida", 0.0)
    clr_a = "#ea580c" if pct_a > 50 else ("#eab308" if pct_a > 20 else "#22c55e")
    emj_a = "🔴" if pct_a > 50 else ("🟡" if pct_a > 20 else "🟢")

    with container.container():
        st.markdown("#### 📊 Resultado del Análisis Automático")
        st.markdown(f"""
        <div style='text-align:center;margin:1rem 0 1.5rem'>
            <div style='font-size:0.85rem;color:#64748b;text-transform:uppercase;
                        letter-spacing:.08em;margin-bottom:.5rem'>
                Total de comida en el plato
            </div>
            <div style='background:linear-gradient(135deg,{clr_a}cc,{clr_a}88);
                        color:white;border-radius:100px;padding:.6rem 2rem;
                        font-size:2.2rem;font-weight:800;display:inline-block;
                        box-shadow:0 4px 24px {clr_a}55;'>
                {emj_a} {pct_a:.1f}%
            </div>
            <div style='font-size:0.8rem;color:#94a3b8;margin-top:.5rem'>
                Retire la charola para nueva medición
            </div>
        </div>
        """, unsafe_allow_html=True)

        m_auto_cols = st.columns(len(meta["class_names"]))
        for i, (cname, ccolor) in enumerate(zip(meta["class_names"], meta["colors"])):
            pct_c = stats_a.get(cname, {}).get("pct_total", 0.0)
            css_c = _rgb_css(ccolor)
            with m_auto_cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{cname}</div>
                    <div class="value" style="color:{css_c}">{pct_c:.1f}</div>
                    <div class="unit">% del frame</div>
                </div>
                """, unsafe_allow_html=True)

        if frame_rgb is not None:
            pil_auto = Image.fromarray(frame_rgb)
            img_auto_resized = np.array(
                pil_auto.resize(
                    (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
                )
            )
            c1a, c2a, c3a = st.columns(3)
            with c1a:
                st.markdown("**🖼️ Frame capturado**")
                st.image(img_auto_resized, use_container_width=True)
            with c2a:
                st.markdown("**🎨 Máscara predicha**")
                if mask_rgb is not None:
                    st.image(mask_rgb, use_container_width=True)
            with c3a:
                st.markdown("**🔀 Superposición**")
                if overlay_rgb is not None:
                    st.image(overlay_rgb, use_container_width=True)

        with st.expander("📋 Detalle de píxeles por clase"):
            df_a = pd.DataFrame([
                {
                    "Clase"      : name,
                    "Píxeles"    : stats_a[name]["pixels"],
                    "% del Frame": f"{stats_a[name]['pct_total']:.2f}%",
                    "Tipo"       : "🍽️ Comida" if name in meta["food_classes"] else "Referencia",
                }
                for name in meta["class_names"]
            ])
            st.dataframe(df_a, use_container_width=True, hide_index=True)


# ============================================================
# SIDEBAR — SELECTOR DE MODELO
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ Configuración del Modelo")
    st.markdown("---")

    checkpoints = list_checkpoints()
    if not checkpoints:
        st.error("No se encontraron checkpoints en `checkpoints/`.")
        st.stop()

    # Intentar seleccionar best_model.pth por defecto
    default_idx = next(
        (i for i, c in enumerate(checkpoints) if c == "best_model.pth"), 0
    )
    selected_ckpt = st.selectbox(
        "Checkpoint activo",
        options=checkpoints,
        index=default_idx,
        help="Selecciona el archivo de pesos. Los subpaths indican versiones.",
    )

    # Cargar metadatos del modelo seleccionado
    meta = load_metadata(selected_ckpt)

    st.markdown("---")
    # Leyenda dinámica de clases
    legend_html = (
        f"<div style='color:#64748b;font-size:0.8rem;'>"
        f"<b style='color:#94a3b8'>Modelo:</b> {meta.get('model_name','—')}<br><br>"
        f"<b style='color:#94a3b8'>Clases detectadas:</b><br>"
    )
    for name, color in zip(meta["class_names"], meta["colors"]):
        is_food = name in meta.get("food_classes", [])
        label   = f"<b>{name}</b> 🍽️" if is_food else name
        legend_html += (
            f"<div style='display:flex;align-items:center;gap:6px;margin:5px 0'>"
            f"<div style='width:12px;height:12px;border-radius:50%;"
            f"background:{_rgb_css(color)}'></div>"
            f"<span>{label}</span></div>"
        )
    legend_html += "</div>"
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown("---")

    # ── Panel de calibración del detector automático ──
    with st.expander("🛠️ Calibración — Detector de Charola", expanded=False):
        st.caption("Ajusta estos valores para tu charola y condiciones de luz.")

        calib_motion = st.slider(
            "Umbral de movimiento (px)",
            min_value=200, max_value=8000,
            value=config.TRAY_MOTION_THRESHOLD, step=100,
            help="Píxeles que deben cambiar entre frames para detectar movimiento.",
        )
        calib_area = st.slider(
            "Área mínima de la charola (%)",
            min_value=5, max_value=90,
            value=int(config.TRAY_MIN_AREA_PCT * 100), step=5,
            help="Porcentaje del frame que debe cubrir la charola para ser detectada.",
        ) / 100.0
        calib_stable = st.slider(
            "Frames de estabilidad requeridos",
            min_value=5, max_value=60,
            value=config.TRAY_STABLE_FRAMES_REQUIRED, step=1,
            help="Frames consecutivos quietos antes de capturar (~0.03s/frame).",
        )
        calib_absent = st.slider(
            "Frames para confirmar retiro",
            min_value=5, max_value=60,
            value=config.TRAY_ABSENT_FRAMES_REQUIRED, step=1,
            help="Frames sin charola para reiniciar el ciclo de detección.",
        )
        calib_aspect = st.slider(
            "Relación de aspecto esperada (ancho/alto)",
            min_value=0.8, max_value=3.0,
            value=config.TRAY_EXPECTED_ASPECT, step=0.05,
        )
        calib_tol = st.slider(
            "Tolerancia de aspecto (±)",
            min_value=0.05, max_value=1.0,
            value=config.TRAY_ASPECT_TOL, step=0.05,
        )
        st.markdown("**Rango de color HSV de la charola**")
        st.caption("H: 0-180 · S: 0-255 · V: 0-255")
        hc1, hc2 = st.columns(2)
        with hc1:
            st.caption("Mínimo")
            h_lo = st.number_input("H min", 0, 180, config.TRAY_HSV_LOWER[0], key="h_lo")
            s_lo = st.number_input("S min", 0, 255, config.TRAY_HSV_LOWER[1], key="s_lo")
            v_lo = st.number_input("V min", 0, 255, config.TRAY_HSV_LOWER[2], key="v_lo")
        with hc2:
            st.caption("Máximo")
            h_hi = st.number_input("H max", 0, 180, config.TRAY_HSV_UPPER[0], key="h_hi")
            s_hi = st.number_input("S max", 0, 255, config.TRAY_HSV_UPPER[1], key="s_hi")
            v_hi = st.number_input("V max", 0, 255, config.TRAY_HSV_UPPER[2], key="v_hi")

        calib_hsv_lower = [int(h_lo), int(s_lo), int(v_lo)]
        calib_hsv_upper = [int(h_hi), int(s_hi), int(v_hi)]

    st.markdown("---")
    st.caption(f"🎓 Comedor UNCP · {meta.get('encoder','U-Net')}")


# ============================================================
# HERO HEADER
# ============================================================
st.markdown("""
<div class="hero">
    <h1>🍽️ Análisis de Desperdicio Alimentario</h1>
    <p>Comedor Universitario UNCP · Segmentación semántica con Smaller U-Net + MobileNetV2</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# PESTAÑAS PRINCIPALES
# ============================================================
tab_inference, tab_history, tab_curves, tab_evolution, tab_metrics = st.tabs([
    "🔍 Probar Modelo",
    "📋 Historial de Capturas",
    "📈 Curvas de Entrenamiento",
    "🎞️ Evolución por Época",
    "📊 Métricas Detalladas",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — PRUEBA DEL MODELO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_inference:

    # ── Información del modelo activo ──
    col_mode, col_info = st.columns([2, 1])
    with col_info:
        food_list = ", ".join(f"**{c}**" for c in meta["food_classes"]) or "—"
        st.markdown(f"""
        #### ¿Cómo funciona?
        1. Elige un método de entrada de imagen.
        2. El modelo segmentará las regiones: {food_list}.
        3. Verás la máscara predicha y el **% total de ingredientes**.
        """)
        st.info(f"Modelo: **{selected_ckpt}** · {meta['num_classes']} clases")

    with col_mode:
        modo_entrada = st.radio(
            "Método de entrada:",
            options=[
                "📁 Subir Imagen",
                "📷 Tomar Foto",
                "🔌 Cámara Local (OpenCV)",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

    st.markdown("---")

    # ──────────────────────────────────────────────────────
    # MODO 1 — SUBIR IMAGEN
    # ──────────────────────────────────────────────────────
    if modo_entrada == "📁 Subir Imagen":
        uploaded = st.file_uploader(
            "Arrastra o selecciona una imagen de la charola",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )
        pil_img_to_infer = Image.open(uploaded) if uploaded else None

        if pil_img_to_infer is None:
            st.markdown("""
            <div style='text-align:center;padding:3rem 0;color:#475569;'>
                <div style='font-size:3rem'>📁</div>
                <div style='font-size:1.1rem;margin-top:.5rem'>Sube una imagen para comenzar el análisis</div>
            </div>
            """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────
    # MODO 2 — TOMAR FOTO (st.camera_input)
    # ──────────────────────────────────────────────────────
    elif modo_entrada == "📷 Tomar Foto":
        cam_photo = st.camera_input(
            "Apunta la cámara a la charola y toma la foto",
            label_visibility="collapsed",
        )
        pil_img_to_infer = Image.open(cam_photo) if cam_photo else None

        if pil_img_to_infer is None:
            st.markdown("""
            <div style='text-align:center;padding:2rem 0;color:#475569;'>
                <div style='font-size:1rem;margin-top:.5rem'>Activa tu cámara y haz clic en el botón para capturar la foto.</div>
            </div>
            """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────
    # MODO 3 — CÁMARA LOCAL (OpenCV)
    # ──────────────────────────────────────────────────────
    else:
        import cv2

        st.markdown("""
        <div style='background:rgba(234,179,8,0.08);border:1px solid rgba(234,179,8,0.3);
                    border-radius:10px;padding:.75rem 1.2rem;margin-bottom:1rem;font-size:0.85rem;color:#fbbf24;'>
            ⚠️ <b>Solo funciona localmente.</b> Esta opción requiere que la cámara esté físicamente
            conectada a la computadora donde se ejecuta Streamlit.
        </div>
        """, unsafe_allow_html=True)

        # ── Controles de configuración de la cámara ──
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1.5, 1.5])

        with ctrl_col1:
            cam_index = st.number_input(
                "Índice de cámara",
                min_value=0,
                max_value=3,
                value=0,
                step=1,
                help="0 = cámara integrada por defecto. Aumenta si tienes una cámara USB adicional.",
            )

        with ctrl_col2:
            sub_modo = st.radio(
                "Modo de operación:",
                options=["🎥 Inferencia Continua", "📸 Captura Manual", "🤖 Captura Automática"],
                horizontal=True,
            )

        # ══════════════════════════════════════════════
        # SUB-MODO A — INFERENCIA CONTINUA
        # ══════════════════════════════════════════════
        if sub_modo == "🎥 Inferencia Continua":
            st.markdown("""
            <div style='font-size:0.82rem;color:#64748b;margin-bottom:.5rem;'>
                El modelo segmentará cada fotograma en tiempo real. La velocidad depende del hardware disponible.
            </div>
            """, unsafe_allow_html=True)

            run_cam = st.checkbox("▶️  Encender Cámara", value=False, key="cam_continua_on")

            frame_ph  = st.empty()   # marcador para el video
            stats_ph  = st.empty()   # marcador para las estadísticas en vivo
            mask_ph   = st.empty()   # marcador para la máscara coloreada

            if run_cam:
                model_cam = load_model(selected_ckpt, meta["num_classes"])
                cap = cv2.VideoCapture(int(cam_index))

                if not cap.isOpened():
                    st.error(f"❌ No se pudo abrir la cámara con índice {cam_index}. Verifica que esté conectada.")
                else:
                    col_feed, col_mask_live = frame_ph.columns(2)
                    while st.session_state.get("cam_continua_on", False):
                        ret, frame = cap.read()
                        if not ret:
                            frame_ph.warning("⚠️ No se pudo leer el frame. Revisa la conexión de la cámara.")
                            break

                        # Convertir BGR (OpenCV) → RGB → PIL
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_frame = Image.fromarray(frame_rgb)

                        # Inferencia
                        pred_mask_live, overlay_live, stats_live = run_inference(
                            model_cam, pil_frame, meta
                        )
                        mask_rgb_live = mask_to_rgb(pred_mask_live, meta["colors"])

                        # Actualizar video y máscara
                        col_feed, col_mask_live = frame_ph.columns(2)
                        with col_feed:
                            st.markdown("**🎥 Feed en vivo + Overlay**")
                            st.image(overlay_live, channels="RGB", use_container_width=True)
                        with col_mask_live:
                            st.markdown("**🎨 Máscara en vivo**")
                            st.image(mask_rgb_live, use_container_width=True)

                        # Actualizar estadísticas en vivo
                        pct_live   = stats_live.get("pct_comida", 0.0)
                        clr_live   = "#ea580c" if pct_live > 50 else ("#eab308" if pct_live > 20 else "#22c55e")
                        emj_live   = "🔴" if pct_live > 50 else ("🟡" if pct_live > 20 else "🟢")
                        class_cols = stats_ph.columns(len(meta["class_names"]) + 1)
                        with class_cols[0]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="label">🍽️ Total comida</div>
                                <div class="value" style="color:{clr_live}">{emj_live} {pct_live:.1f}</div>
                                <div class="unit">%</div>
                            </div>
                            """, unsafe_allow_html=True)
                        for i, (cname, ccolor) in enumerate(zip(meta["class_names"], meta["colors"])):
                            pct_c   = stats_live.get(cname, {}).get("pct_total", 0.0)
                            css_c   = _rgb_css(ccolor)
                            with class_cols[i + 1]:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <div class="label">{cname}</div>
                                    <div class="value" style="color:{css_c}">{pct_c:.1f}</div>
                                    <div class="unit">%</div>
                                </div>
                                """, unsafe_allow_html=True)

                    cap.release()

        # ══════════════════════════════════════════════
        # SUB-MODO B — CAPTURA MANUAL
        # ══════════════════════════════════════════════
        elif sub_modo == "📸 Captura Manual":
            st.markdown("""
            <div style='font-size:0.82rem;color:#64748b;margin-bottom:.5rem;'>
                La cámara muestra el video en vivo. Cuando estés listo, haz clic en
                <b>📸 Capturar y Analizar</b> para tomar el frame actual y segmentarlo.
            </div>
            """, unsafe_allow_html=True)

            run_visor  = st.checkbox("▶️  Encender Visor de Cámara", value=False, key="cam_visor_on")
            capture_btn = st.button("📸 Capturar y Analizar", disabled=not run_visor)

            visor_ph   = st.empty()
            result_ph  = st.empty()

            # Guardar el último frame capturado en session_state
            if "captured_frame" not in st.session_state:
                st.session_state["captured_frame"] = None

            if run_visor:
                cap_visor = cv2.VideoCapture(int(cam_index))
                if not cap_visor.isOpened():
                    st.error(f"❌ No se pudo abrir la cámara con índice {cam_index}.")
                else:
                    while st.session_state.get("cam_visor_on", False):
                        ret_v, frame_v = cap_visor.read()
                        if not ret_v:
                            visor_ph.warning("⚠️ No se pudo leer el frame.")
                            break

                        frame_v_rgb = cv2.cvtColor(frame_v, cv2.COLOR_BGR2RGB)

                        # Guardar el frame más reciente para cuando se presione "Capturar"
                        st.session_state["captured_frame"] = frame_v_rgb.copy()

                        # Mostrar visor en vivo (sin inferencia para máxima fluidez)
                        visor_ph.image(frame_v_rgb, channels="RGB", use_container_width=True,
                                       caption="📷 Vista previa en vivo — presiona 'Capturar y Analizar' cuando estés listo")

                        if capture_btn:
                            break   # Salir del bucle para procesar el frame capturado

                    cap_visor.release()

            # Procesar el frame capturado al presionar el botón
            if capture_btn and st.session_state["captured_frame"] is not None:
                pil_captured = Image.fromarray(st.session_state["captured_frame"])
                model_cap    = load_model(selected_ckpt, meta["num_classes"])

                with st.spinner("Segmentando el frame capturado…"):
                    pred_mask_cap, overlay_cap, stats_cap = run_inference(
                        model_cap, pil_captured, meta
                    )
                    mask_rgb_cap = mask_to_rgb(pred_mask_cap, meta["colors"])

                pct_cap   = stats_cap.get("pct_comida", 0.0)
                clr_cap   = "#ea580c" if pct_cap > 50 else ("#eab308" if pct_cap > 20 else "#22c55e")
                emj_cap   = "🔴" if pct_cap > 50 else ("🟡" if pct_cap > 20 else "🟢")

                with result_ph.container():
                    st.markdown("#### 📊 Resultado del Análisis")
                    st.markdown(f"""
                    <div style='text-align:center;margin:1rem 0 1.5rem'>
                        <div style='font-size:0.85rem;color:#64748b;text-transform:uppercase;
                                    letter-spacing:.08em;margin-bottom:.5rem'>
                            Total de comida en el plato
                        </div>
                        <div style='background:linear-gradient(135deg,{clr_cap}cc,{clr_cap}88);
                                    color:white;border-radius:100px;padding:.6rem 2rem;
                                    font-size:2.2rem;font-weight:800;display:inline-block;
                                    box-shadow:0 4px 24px {clr_cap}55;'>
                            {emj_cap} {pct_cap:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    m_cols_cap = st.columns(len(meta["class_names"]))
                    for i, (cname, ccolor) in enumerate(zip(meta["class_names"], meta["colors"])):
                        pct_c = stats_cap.get(cname, {}).get("pct_total", 0.0)
                        css_c = _rgb_css(ccolor)
                        with m_cols_cap[i]:
                            st.markdown(f"""
                            <div class="metric-card">
                                <div class="label">{cname}</div>
                                <div class="value" style="color:{css_c}">{pct_c:.1f}</div>
                                <div class="unit">% del frame</div>
                            </div>
                            """, unsafe_allow_html=True)

                    img_cap_resized = np.array(
                        pil_captured.resize(
                            (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
                        )
                    )
                    c1_cap, c2_cap, c3_cap = st.columns(3)
                    with c1_cap:
                        st.markdown("**🖼️ Frame capturado**")
                        st.image(img_cap_resized, use_container_width=True)
                    with c2_cap:
                        st.markdown("**🎨 Máscara predicha**")
                        st.image(mask_rgb_cap, use_container_width=True)
                    with c3_cap:
                        st.markdown("**🔀 Superposición**")
                        st.image(overlay_cap, use_container_width=True)

                    with st.expander("📋 Detalle de píxeles por clase"):
                        df_cap = pd.DataFrame([
                            {
                                "Clase"      : name,
                                "Píxeles"    : stats_cap[name]["pixels"],
                                "% del Frame": f"{stats_cap[name]['pct_total']:.2f}%",
                                "Tipo"       : "🍽️ Comida" if name in meta["food_classes"] else "Referencia",
                            }
                            for name in meta["class_names"]
                        ])
                        st.dataframe(df_cap, use_container_width=True, hide_index=True)

        # ══════════════════════════════════════════════
        # SUB-MODO C — CAPTURA AUTOMÁTICA
        # ══════════════════════════════════════════════
        elif sub_modo == "🤖 Captura Automática":
            st.markdown("""
            <div style='font-size:0.82rem;color:#64748b;margin-bottom:.5rem;'>
                El sistema detecta automáticamente la charola y captura la imagen
                cuando esté completamente dentro del módulo y sin movimiento.
                Los resultados se guardan en <code>data/registro_predicciones.csv</code>.
            </div>
            """, unsafe_allow_html=True)

            # ── Inicializar estado de la máquina en session_state ──
            if "tray_state"      not in st.session_state:
                st.session_state["tray_state"]     = TrayState.WAITING
            if "auto_frame"      not in st.session_state:
                st.session_state["auto_frame"]     = None
            if "auto_stats"      not in st.session_state:
                st.session_state["auto_stats"]     = None
            if "auto_mask_rgb"   not in st.session_state:
                st.session_state["auto_mask_rgb"]  = None
            if "auto_overlay"    not in st.session_state:
                st.session_state["auto_overlay"]   = None

            run_auto = st.checkbox(
                "▶️  Encender Detector Automático",
                value=False,
                key="cam_auto_on",
            )

            visor_auto_ph  = st.empty()
            result_auto_ph = st.empty()

            if run_auto:
                detector = TrayDetector(
                    hsv_lower              = calib_hsv_lower,
                    hsv_upper              = calib_hsv_upper,
                    motion_threshold       = calib_motion,
                    min_area_pct           = calib_area,
                    stable_frames_required = calib_stable,
                    absent_frames_required = calib_absent,
                    aspect_expected        = calib_aspect,
                    aspect_tol             = calib_tol,
                )

                cap_auto = cv2.VideoCapture(int(cam_index))
                if not cap_auto.isOpened():
                    st.error(f"❌ No se pudo abrir la cámara con índice {cam_index}.")
                else:
                    current_state = st.session_state["tray_state"]

                    while st.session_state.get("cam_auto_on", False):
                        ret_a, frame_a = cap_auto.read()
                        if not ret_a:
                            visor_auto_ph.warning("⚠️ No se pudo leer el frame.")
                            break

                        current_state = st.session_state["tray_state"]
                        tray_present, capture_ready, frame_annotated = detector.process_frame(
                            frame_a, current_state
                        )
                        frame_rgb = cv2.cvtColor(frame_annotated, cv2.COLOR_BGR2RGB)

                        # ── ESTADO: ESPERA ──
                        if current_state == TrayState.WAITING:
                            visor_auto_ph.image(
                                frame_rgb,
                                channels="RGB",
                                use_container_width=True,
                                caption="🤖 Modo automático — esperando charola",
                            )
                            if capture_ready:
                                # Guardar el frame limpio (sin anotaciones)
                                clean_rgb = cv2.cvtColor(frame_a, cv2.COLOR_BGR2RGB)
                                st.session_state["auto_frame"]  = clean_rgb.copy()
                                st.session_state["tray_state"]  = TrayState.RESULT

                                # Ejecutar inferencia
                                model_auto = load_model(selected_ckpt, meta["num_classes"])
                                pil_auto   = Image.fromarray(clean_rgb)
                                with st.spinner("Segmentando la charola…"):
                                    pred_auto, overlay_auto, stats_auto = run_inference(
                                        model_auto, pil_auto, meta
                                    )
                                st.session_state["auto_stats"]    = stats_auto
                                st.session_state["auto_mask_rgb"] = mask_to_rgb(pred_auto, meta["colors"])
                                st.session_state["auto_overlay"]  = overlay_auto

                                # Persistir en CSV
                                _save_prediction(stats_auto, meta)

                                _render_auto_result(
                                    result_auto_ph,
                                    stats_auto,
                                    meta,
                                    st.session_state["auto_frame"],
                                    st.session_state["auto_mask_rgb"],
                                    st.session_state["auto_overlay"],
                                )

                                # Mantener viva la cámara para detectar el retiro
                                # de la charola y volver automáticamente a WAITING.
                                st.session_state["tray_state"] = TrayState.REMOVING
                                detector.reset()
                                continue

                        # ── ESTADO: MOSTRANDO RESULTADO / ESPERANDO RETIRO ──
                        elif current_state in (TrayState.RESULT, TrayState.REMOVING):
                            st.session_state["tray_state"] = TrayState.REMOVING
                            visor_auto_ph.image(
                                frame_rgb,
                                channels="RGB",
                                use_container_width=True,
                                caption="Retire la charola para continuar",
                            )
                            # Comprobar si la charola fue retirada
                            if detector.absent_count >= calib_absent:
                                st.session_state["tray_state"]    = TrayState.WAITING
                                st.session_state["auto_frame"]    = None
                                st.session_state["auto_stats"]    = None
                                st.session_state["auto_mask_rgb"] = None
                                st.session_state["auto_overlay"]  = None
                                detector.reset()
                                result_auto_ph.empty()
                                continue

                    cap_auto.release()

            # ── Mostrar resultados si están disponibles ──
            if (
                st.session_state.get("tray_state") in (TrayState.RESULT, TrayState.REMOVING)
                and st.session_state.get("auto_stats") is not None
            ):
                _render_auto_result(
                    result_auto_ph,
                    st.session_state["auto_stats"],
                    meta,
                    st.session_state.get("auto_frame"),
                    st.session_state.get("auto_mask_rgb"),
                    st.session_state.get("auto_overlay"),
                )

        pil_img_to_infer = None  # La cámara no usa el flujo unificado de inferencia

    # ──────────────────────────────────────────────────────
    # RESULTADO UNIFICADO (Modos: Subir Imagen y Tomar Foto)
    # ──────────────────────────────────────────────────────
    if modo_entrada in ("📁 Subir Imagen", "📷 Tomar Foto") and pil_img_to_infer is not None:
        model = load_model(selected_ckpt, meta["num_classes"])

        with st.spinner("Ejecutando inferencia…"):
            pred_mask, overlay, stats = run_inference(model, pil_img_to_infer, meta)
            mask_rgb = mask_to_rgb(pred_mask, meta["colors"])

        pct_comida = stats.get("pct_comida", 0.0)

        st.markdown("#### 📊 Resultado del Análisis")

        # Badge de porcentaje total de comida
        color_badge = "#ea580c" if pct_comida > 50 else ("#eab308" if pct_comida > 20 else "#22c55e")
        emoji       = "🔴" if pct_comida > 50 else ("🟡" if pct_comida > 20 else "🟢")
        st.markdown(f"""
        <div style='text-align:center;margin:1rem 0 1.5rem'>
            <div style='font-size:0.85rem;color:#64748b;text-transform:uppercase;
                        letter-spacing:.08em;margin-bottom:.5rem'>
                Total de comida en el plato
            </div>
            <div style='background:linear-gradient(135deg,{color_badge}cc,{color_badge}88);
                        color:white;border-radius:100px;padding:.6rem 2rem;
                        font-size:2.2rem;font-weight:800;display:inline-block;
                        box-shadow:0 4px 24px {color_badge}55;'>
                {emoji} {pct_comida:.1f}%
            </div>
            <div style='font-size:0.8rem;color:#94a3b8;margin-top:.5rem'>
                suma del porcentaje de cada clase de comida detectada
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Tarjetas por clase (dinámicas)
        class_names = meta["class_names"]
        colors      = meta["colors"]
        m_cols = st.columns(len(class_names))
        for i, (name, color) in enumerate(zip(class_names, colors)):
            pct     = stats.get(name, {}).get("pct_total", 0.0)
            col_css = _rgb_css(color)
            with m_cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{name}</div>
                    <div class="value" style="color:{col_css}">{pct:.1f}</div>
                    <div class="unit">% del frame</div>
                </div>
                """, unsafe_allow_html=True)

        img_resized = np.array(
            pil_img_to_infer.convert("RGB").resize(
                (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), Image.BILINEAR
            )
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**🖼️ Imagen original**")
            st.image(img_resized, use_container_width=True)
        with c2:
            st.markdown("**🎨 Máscara predicha**")
            st.image(mask_rgb, use_container_width=True)
        with c3:
            st.markdown("**🔀 Superposición**")
            st.image(overlay, use_container_width=True)

        with st.expander("📋 Detalle de píxeles por clase"):
            df_stats = pd.DataFrame([
                {
                    "Clase"      : name,
                    "Píxeles"    : stats[name]["pixels"],
                    "% del Frame": f"{stats[name]['pct_total']:.2f}%",
                    "Tipo"       : "🍽️ Comida" if name in meta["food_classes"] else "Referencia",
                }
                for name in class_names
            ])
            st.dataframe(df_stats, use_container_width=True, hide_index=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — HISTORIAL DE CAPTURAS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_history:
    st.markdown("#### 📋 Registro Histórico de Capturas Automáticas")

    hist_path = config.PREDICTIONS_LOG_CSV
    history_repository = PredictionCsvRepository(hist_path)
    try:
        history_records = history_repository.export_records()
    except Exception as exc:
        st.error(f"No se pudo leer el historial de capturas: {exc}")
        history_records = []

    if not history_records:
        st.info(
            "Aún no hay capturas registradas. "
            "Usa el modo **🤖 Captura Automática** en la cámara local para comenzar."
        )
    else:
        df_hist = pd.DataFrame(history_records)
        df_hist["fecha_hora"] = pd.to_datetime(df_hist["fecha_hora"], errors="coerce")
        df_hist["total_comida_pct"] = pd.to_numeric(
            df_hist["residuo_visual_total_pct"],
            errors="coerce",
        ).fillna(0.0)

        if df_hist.empty:
            st.info("El archivo de registro existe pero no contiene datos aún.")
        else:
            # ── Métricas de resumen ──
            total_capturas = len(df_hist)
            avg_comida     = df_hist["total_comida_pct"].mean()
            max_comida     = df_hist["total_comida_pct"].max()
            min_comida     = df_hist["total_comida_pct"].min()

            hm1, hm2, hm3, hm4 = st.columns(4)
            for col, label, val, unit, color in [
                (hm1, "Total de capturas", total_capturas, "registros", "#60a5fa"),
                (hm2, "Promedio comida",   f"{avg_comida:.1f}",   "%", "#a78bfa"),
                (hm3, "Máximo comida",     f"{max_comida:.1f}",   "%", "#ea580c"),
                (hm4, "Mínimo comida",     f"{min_comida:.1f}",   "%", "#22c55e"),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value" style="color:{color}">{val}</div>
                    <div class="unit">{unit}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # ── Filtro por rango de fechas ──
            st.markdown("**Filtrar por fecha:**")
            date_min = df_hist["fecha_hora"].dt.date.min()
            date_max = df_hist["fecha_hora"].dt.date.max()
            fc1, fc2 = st.columns(2)
            with fc1:
                fecha_desde = st.date_input("Desde", value=date_min, min_value=date_min, max_value=date_max)
            with fc2:
                fecha_hasta = st.date_input("Hasta", value=date_max, min_value=date_min, max_value=date_max)

            mask_dates = (
                (df_hist["fecha_hora"].dt.date >= fecha_desde) &
                (df_hist["fecha_hora"].dt.date <= fecha_hasta)
            )
            df_filtered = df_hist[mask_dates].copy()

            st.markdown(f"**{len(df_filtered)}** capturas en el rango seleccionado.")

            # ── Tabla de datos ──
            st.dataframe(
                df_filtered.sort_values("fecha_hora", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

            # ── Gráfico de evolución de % comida ──
            if len(df_filtered) > 1:
                st.markdown("---")
                st.markdown("#### 📈 Evolución del % de Comida Detectado")
                fig_h, ax_h = plt.subplots(figsize=(10, 3.5), facecolor="#0f1117")
                ax_h.set_facecolor("#1a1f35")
                ax_h.plot(
                    df_filtered["fecha_hora"],
                    df_filtered["total_comida_pct"],
                    color="#a78bfa", linewidth=2, marker="o", markersize=4,
                )
                ax_h.axhline(avg_comida, color="#60a5fa", linestyle="--",
                             linewidth=1.2, alpha=0.7, label=f"Promedio {avg_comida:.1f}%")
                ax_h.set_ylabel("% Comida", color="#94a3b8", fontsize=9)
                ax_h.set_xlabel("Fecha / Hora", color="#64748b", fontsize=9)
                ax_h.tick_params(colors="#94a3b8", axis="both")
                ax_h.spines["top"].set_visible(False)
                ax_h.spines["right"].set_visible(False)
                ax_h.spines["bottom"].set_color("#334155")
                ax_h.spines["left"].set_color("#334155")
                ax_h.grid(True, alpha=0.15, color="#334155")
                ax_h.legend(framealpha=0.2, labelcolor="#cbd5e1", fontsize=9)
                fig_h.autofmt_xdate()
                fig_h.tight_layout(pad=1.5)
                st.pyplot(fig_h)
                plt.close(fig_h)

            # ── Descarga del CSV ──
            st.markdown("---")
            csv_bytes_hist = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Descargar registro completo (.csv)",
                data=csv_bytes_hist,
                file_name="registro_predicciones.csv",
                mime="text/csv",
            )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — CURVAS DE ENTRENAMIENTO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_curves:
    curves_path = _resolve(os.path.join(meta["results_dir"], "training_curves.png"))
    log_path    = _resolve(meta["log_csv"])

    if os.path.exists(curves_path):
        st.markdown("#### 📈 Curvas de Pérdida y Métricas")
        st.image(curves_path, use_container_width=True)
    else:
        st.warning(f"No se encontró `{meta['results_dir']}/training_curves.png`.")

    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        val_df = df[df["phase"] == "val"].copy()

        if not val_df.empty:
            best_row = val_df.loc[val_df["mIoU"].idxmax()]
            st.markdown("---")
            st.markdown("#### 🏆 Mejor Época (Validación)")
            b1, b2, b3, b4 = st.columns(4)
            best_metrics = [
                ("Época",          int(best_row["epoch"]),              "#60a5fa"),
                ("mIoU",           f"{best_row['mIoU']:.4f}",          "#4ade80"),
                ("Dice Score",     f"{best_row['mean_Dice']:.4f}",      "#4ade80"),
                ("Pixel Accuracy", f"{best_row['pixel_accuracy']:.4f}", "#60a5fa"),
            ]
            for col, (label, val, clr) in zip([b1, b2, b3, b4], best_metrics):
                col.markdown(f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value" style="color:{clr}">{val}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 📋 Log Completo de Entrenamiento")
        phase_sel = st.radio("Filtrar por fase:", ["Todas", "train", "val"], horizontal=True)
        df_show   = df if phase_sel == "Todas" else df[df["phase"] == phase_sel]
        num_cols  = ["loss", "pixel_accuracy", "mIoU", "mean_Dice", "mean_DPA"]
        df_fmt    = df_show.copy()
        for c in num_cols:
            if c in df_fmt.columns:
                df_fmt[c] = df_fmt[c].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "")
        st.dataframe(df_fmt, use_container_width=True, hide_index=True, height=350)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Descargar CSV", data=csv_bytes,
                           file_name="training_log.csv", mime="text/csv")
    else:
        st.warning(f"No se encontró el log `{meta['log_csv']}`.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — EVOLUCIÓN POR ÉPOCA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_evolution:
    results_abs = _resolve(meta["results_dir"])
    pred_files  = sorted([
        f for f in os.listdir(results_abs)
        if f.startswith("pred_epoch") and f.endswith(".png")
    ]) if os.path.isdir(results_abs) else []

    if not pred_files:
        st.warning(f"No se encontraron imágenes de predicción en `{meta['results_dir']}`.")
    else:
        def _epoch_num(fname: str) -> int:
            try:
                return int(fname.split("epoch")[1].split("_")[0])
            except Exception:
                return 0

        epoch_nums = [_epoch_num(f) for f in pred_files]
        st.markdown("#### 🎞️ Evolución de las Predicciones durante el Entrenamiento")
        st.markdown(f"**{len(pred_files)}** imágenes guardadas · modelo `{selected_ckpt}`")

        selected_epoch = st.select_slider(
            "Seleccionar época", options=epoch_nums,
            value=epoch_nums[-1], format_func=lambda e: f"Época {e}",
        )
        sel_idx  = epoch_nums.index(selected_epoch)
        sel_path = os.path.join(results_abs, pred_files[sel_idx])
        st.image(sel_path, use_container_width=True,
                 caption=f"Predicciones — Época {selected_epoch}")

        nav_l, nav_r = st.columns(2)
        if sel_idx > 0:
            nav_l.info(f"← Época anterior: {epoch_nums[sel_idx - 1]}")
        if sel_idx < len(epoch_nums) - 1:
            nav_r.info(f"Época siguiente: {epoch_nums[sel_idx + 1]} →")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — MÉTRICAS DETALLADAS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_metrics:
    log_path2 = _resolve(meta["log_csv"])

    if not os.path.exists(log_path2):
        st.warning(f"No se encontró el log `{meta['log_csv']}`.")
    else:
        df2      = pd.read_csv(log_path2)
        train_df = df2[df2["phase"] == "train"]
        val_df2  = df2[df2["phase"] == "val"]

        metric_options = {
            "Pérdida (Loss)": "loss",
            "Pixel Accuracy": "pixel_accuracy",
            "mIoU":           "mIoU",
            "Dice Score":     "mean_Dice",
            "DPA Promedio":   "mean_DPA",
        }
        selected_metrics = st.multiselect(
            "Selecciona las métricas a graficar:",
            options=list(metric_options.keys()),
            default=["mIoU", "Dice Score", "Pérdida (Loss)"],
        )

        if not selected_metrics:
            st.info("Selecciona al menos una métrica.")
        else:
            n = len(selected_metrics)
            fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), facecolor="#0f1117")
            if n == 1:
                axes = [axes]
            palette = {"train": "#60a5fa", "val": "#a78bfa"}
            for ax, label in zip(axes, selected_metrics):
                col = metric_options[label]
                ax.set_facecolor("#1a1f35")
                ax.tick_params(colors="#94a3b8")
                for spine in ["bottom", "left"]:
                    ax.spines[spine].set_color("#334155")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                if col in train_df.columns:
                    ax.plot(train_df["epoch"], train_df[col], label="Train",
                            linewidth=2.2, color=palette["train"], alpha=0.9)
                if col in val_df2.columns:
                    ax.plot(val_df2["epoch"], val_df2[col], label="Val",
                            linewidth=2.2, linestyle="--", color=palette["val"], alpha=0.9)
                ax.set_title(label, fontweight="bold", color="#e2e8f0", fontsize=11)
                ax.set_xlabel("Época", color="#64748b", fontsize=9)
                ax.legend(framealpha=0.2, labelcolor="#cbd5e1", fontsize=9)
                ax.grid(True, alpha=0.15, color="#334155")
            fig.tight_layout(pad=2)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")
        st.markdown("#### 📋 Resumen Estadístico")
        summary_cols = ["loss", "pixel_accuracy", "mIoU", "mean_Dice", "mean_DPA"]
        avail_cols   = [c for c in summary_cols if c in df2.columns]
        tabs_phases  = st.tabs(["🔵 Train", "🟣 Validación"])
        for phase, t in zip(["train", "val"], tabs_phases):
            with t:
                phase_df = df2[df2["phase"] == phase][avail_cols]
                stats_df = phase_df.describe().T[["mean", "min", "max", "std"]]
                stats_df.columns = ["Media", "Mínimo", "Máximo", "Desv. Estd."]
                stats_df = stats_df.map(lambda x: f"{x:.4f}")
                st.dataframe(stats_df, use_container_width=True)
