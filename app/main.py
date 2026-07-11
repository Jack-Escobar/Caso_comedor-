"""
app/main.py — Interfaz Web Streamlit
Smaller U-Net · Estimación de Desperdicio Alimentario — Comedor UNCP
Soporta múltiples modelos con distintas clases de segmentación mediante
metadatos JSON asociados a cada checkpoint.
"""

import os
import sys
from pathlib import Path

import pandas as pd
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
)
from app.data import PredictionCsvRepository
from app.views.dashboard import render_dashboard
from app.views.new_analysis import render_new_analysis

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

    # Intentar seleccionar el checkpoint operativo por defecto
    default_idx = next(
        (i for i, c in enumerate(checkpoints) if c == config.DEFAULT_CHECKPOINT), 0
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
tab_dashboard, tab_inference, tab_history, tab_curves, tab_evolution, tab_metrics = st.tabs([
    "Panel Ejecutivo",
    "Nuevo Analisis",
    "Historial",
    "Curvas",
    "Epocas",
    "Metricas",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_dashboard:
    render_dashboard()


# TAB 2 — PRUEBA DEL MODELO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_inference:
    render_new_analysis(
        selected_ckpt,
        meta,
        detector_config={
            "hsv_lower": calib_hsv_lower,
            "hsv_upper": calib_hsv_upper,
            "motion_threshold": calib_motion,
            "min_area_pct": calib_area,
            "stable_frames_required": calib_stable,
            "absent_frames_required": calib_absent,
            "aspect_expected": calib_aspect,
            "aspect_tol": calib_tol,
        },
    )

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
