"""
app/main.py — Interfaz Web Streamlit
Smaller U-Net · Estimación de Desperdicio Alimentario — Comedor UNCP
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
import matplotlib.patches as mpatches
import streamlit as st

# ── Path al directorio raíz del proyecto ──
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from app.inference import (
    list_checkpoints,
    load_model,
    run_inference,
    mask_to_rgb,
    CLASS_COLORS,
)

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
    /* ─── Fuente y fondo general ─── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    /* ─── Encabezado hero ─── */
    .hero {
        background: linear-gradient(135deg, #1a1f35 0%, #0d1b2a 50%, #162032 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4fc3f7, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.4rem 0;
    }
    .hero p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* ─── Tarjetas de métricas ─── */
    .metric-card {
        background: linear-gradient(135deg, #1e2340, #151929);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
        margin-bottom: 1rem;
    }
    .metric-card .label {
        font-size: 0.75rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    .metric-card .unit {
        font-size: 0.85rem;
        color: #94a3b8;
    }
    .metric-card.highlight .value { color: #fb923c; }
    .metric-card.good       .value { color: #4ade80; }
    .metric-card.info       .value { color: #60a5fa; }

    /* ─── Badge de porcentaje de comida ─── */
    .food-badge {
        background: linear-gradient(135deg, #ea580c, #f97316);
        color: white;
        border-radius: 100px;
        padding: 0.6rem 1.6rem;
        font-size: 1.6rem;
        font-weight: 800;
        display: inline-block;
        box-shadow: 0 4px 20px rgba(249,115,22,0.45);
        letter-spacing: -0.02em;
    }

    /* ─── Leyenda de clases ─── */
    .legend-item {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
        color: #cbd5e1;
    }
    .legend-dot {
        width: 14px;
        height: 14px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* ─── Sección info CSV ─── */
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 1.5rem 0 0.8rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ─── Tabs ─── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.1);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
        font-weight: 500;
    }

    /* ─── Uploader ─── */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(100, 160, 255, 0.3);
        border-radius: 12px;
        background: rgba(30,35,60,0.4);
        padding: 1rem;
    }

    /* ─── Ocultar menú Streamlit ─── */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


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

    selected_ckpt = st.selectbox(
        "Checkpoint activo",
        options=checkpoints,
        index=checkpoints.index("best_model.pth") if "best_model.pth" in checkpoints else 0,
        help="Selecciona el archivo de pesos del modelo a usar para la inferencia.",
    )

    st.markdown("---")
    st.markdown("""
    <div style='color:#64748b;font-size:0.8rem;'>
        <b style='color:#94a3b8'>Clases detectadas:</b><br>
    """ + "".join([
        f"<div style='display:flex;align-items:center;gap:6px;margin:4px 0'>"
        f"<div style='width:12px;height:12px;border-radius:50%;background:rgb({c[0]},{c[1]},{c[2]})'></div>"
        f"<span>{name}</span></div>"
        for name, c in zip(config.CLASS_NAMES, CLASS_COLORS)
    ]) + """
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("🎓 Comedor UNCP — U-Net + MobileNetV2")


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
tab_inference, tab_curves, tab_evolution, tab_metrics = st.tabs([
    "🔍 Probar Modelo",
    "📈 Curvas de Entrenamiento",
    "🎞️ Evolución por Época",
    "📊 Métricas Detalladas",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — PRUEBA DEL MODELO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_inference:
    col_up, col_info = st.columns([2, 1])

    with col_info:
        st.markdown("""
        #### ¿Cómo funciona?
        1. Sube una fotografía de la charola de comida.
        2. El modelo segmentará automáticamente las regiones de:  
           **arroz**, **papa**, **pollo** y **salsa**.
        3. Verás la máscara predicha, la superposición y el **% total de ingredientes**.
        """)
        st.info(f"Modelo cargado: **{selected_ckpt}**")

    with col_up:
        uploaded = st.file_uploader(
            "Arrastra o selecciona una imagen de la charola",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )

    if uploaded:
        # Cargar imagen y modelo
        pil_img = Image.open(uploaded)
        model   = load_model(selected_ckpt)

        with st.spinner("Ejecutando inferencia…"):
            pred_mask, overlay, stats = run_inference(model, pil_img)
            mask_rgb = mask_to_rgb(pred_mask)

        # ── Porcentaje de comida ──
        pct_comida = stats.get("pct_comida", 0.0)

        st.markdown("---")
        st.markdown("#### 📊 Resultado del Análisis")

        # Badge grande del porcentaje total de comida
        color_badge = "#ea580c" if pct_comida > 50 else ("#eab308" if pct_comida > 20 else "#22c55e")
        emoji = "🔴" if pct_comida > 50 else ("🟡" if pct_comida > 20 else "🟢")
        st.markdown(f"""
        <div style='text-align:center;margin:1rem 0 1.5rem'>
            <div style='font-size:0.85rem;color:#64748b;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem'>
                Total de comida en el plato
            </div>
            <div style='background:linear-gradient(135deg,{color_badge}cc,{color_badge}88);
                        color:white;border-radius:100px;padding:.6rem 2rem;
                        font-size:2.2rem;font-weight:800;display:inline-block;
                        box-shadow:0 4px 24px {color_badge}55;'>
                {emoji} {pct_comida:.1f}%
            </div>
            <div style='font-size:0.8rem;color:#94a3b8;margin-top:.5rem'>
                suma del porcentaje de cada ingrediente detectado
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Métricas por clase
        m_cols = st.columns(len(config.CLASS_NAMES))
        css_classes = ["info", "highlight", "good", "highlight", "good"]
        for i, (name, css) in enumerate(zip(config.CLASS_NAMES, css_classes)):
            pct = stats[name]["pct_total"]
            color_map = {"info": "#60a5fa", "highlight": "#fb923c", "good": "#4ade80"}
            col_color = color_map.get(css, "#f1f5f9")
            with m_cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="label">{name}</div>
                    <div class="value" style="color:{col_color}">{pct:.1f}</div>
                    <div class="unit">% del frame</div>
                </div>
                """, unsafe_allow_html=True)

        # Visualizaciones lado a lado
        img_resized = np.array(
            pil_img.convert("RGB").resize(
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

        # Tabla de píxeles por clase
        with st.expander("📋 Detalle de píxeles por clase"):
            df_stats = pd.DataFrame([
                {
                    "Clase": name,
                    "Píxeles": stats[name]["pixels"],
                    "% del Frame": f"{stats[name]['pct_total']:.2f}%",
                }
                for name in config.CLASS_NAMES
            ])
            st.dataframe(df_stats, use_container_width=True, hide_index=True)

    else:
        st.markdown("""
        <div style='text-align:center;padding:4rem 0;color:#475569;'>
            <div style='font-size:3rem'>📷</div>
            <div style='font-size:1.1rem;margin-top:.5rem'>Sube una imagen para comenzar el análisis</div>
        </div>
        """, unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — CURVAS DE ENTRENAMIENTO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_curves:
    curves_path = os.path.join(config.RESULTS_DIR, "training_curves.png")
    log_path    = os.path.join(config.LOGS_DIR,    "training_log.csv")

    if os.path.exists(curves_path):
        st.markdown("#### 📈 Curvas de Pérdida y Métricas")
        st.image(curves_path, use_container_width=True)
    else:
        st.warning("No se encontró `results/training_curves.png`. Ejecuta el entrenamiento primero.")

    if os.path.exists(log_path):
        df = pd.read_csv(log_path)

        # Resumen de mejor época (val)
        val_df = df[df["phase"] == "val"].copy()
        if not val_df.empty:
            best_row = val_df.loc[val_df["mIoU"].idxmax()]

            st.markdown("---")
            st.markdown("#### 🏆 Mejor Época (Validación)")

            b1, b2, b3, b4 = st.columns(4)
            best_metrics = [
                ("Época",          int(best_row["epoch"]),              "",     "info"),
                ("mIoU",           f"{best_row['mIoU']:.4f}",          "",     "good"),
                ("Dice Score",     f"{best_row['mean_Dice']:.4f}",      "",     "good"),
                ("Pixel Accuracy", f"{best_row['pixel_accuracy']:.4f}", "",     "info"),
            ]
            for col, (label, val, unit, css) in zip([b1, b2, b3, b4], best_metrics):
                color_map2 = {"info": "#60a5fa", "good": "#4ade80", "highlight": "#fb923c"}
                col.markdown(f"""
                <div class="metric-card">
                    <div class="label">{label}</div>
                    <div class="value" style="color:{color_map2[css]}">{val}</div>
                    <div class="unit">{unit}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 📋 Log Completo de Entrenamiento")
        phases = ["Todas", "train", "val"]
        phase_sel = st.radio("Filtrar por fase:", phases, horizontal=True)
        df_show = df if phase_sel == "Todas" else df[df["phase"] == phase_sel]

        # Formatear columnas numéricas
        num_cols = ["loss", "pixel_accuracy", "mIoU", "mean_Dice", "mean_DPA"]
        df_fmt = df_show.copy()
        for c in num_cols:
            if c in df_fmt.columns:
                df_fmt[c] = df_fmt[c].apply(lambda x: f"{x:.4f}" if pd.notnull(x) else "")

        st.dataframe(df_fmt, use_container_width=True, hide_index=True, height=350)

        # Botón descarga
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Descargar CSV completo",
            data=csv_bytes,
            file_name="training_log.csv",
            mime="text/csv",
        )
    else:
        st.warning("No se encontró `logs/training_log.csv`.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — EVOLUCIÓN POR ÉPOCA
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_evolution:
    results_dir = config.RESULTS_DIR
    pred_files  = sorted([
        f for f in os.listdir(results_dir)
        if f.startswith("pred_epoch") and f.endswith(".png")
    ]) if os.path.isdir(results_dir) else []

    if not pred_files:
        st.warning("No se encontraron imágenes de predicción por época en `results/`.")
    else:
        # Extraer número de época de cada archivo
        def _epoch_num(fname):
            try:
                return int(fname.split("epoch")[1].split("_")[0])
            except Exception:
                return 0

        epoch_nums = [_epoch_num(f) for f in pred_files]

        st.markdown("#### 🎞️ Evolución de las Predicciones durante el Entrenamiento")
        st.markdown(f"Se encontraron **{len(pred_files)}** imágenes guardadas cada 5 épocas.")

        selected_epoch = st.select_slider(
            "Seleccionar época",
            options=epoch_nums,
            value=epoch_nums[-1],
            format_func=lambda e: f"Época {e}",
        )

        sel_idx  = epoch_nums.index(selected_epoch)
        sel_file = pred_files[sel_idx]
        sel_path = os.path.join(results_dir, sel_file)

        st.image(sel_path, use_container_width=True, caption=f"Predicciones — Época {selected_epoch}")

        # Navegación anterior / siguiente
        nav_l, nav_r = st.columns(2)
        if sel_idx > 0:
            prev_epoch = epoch_nums[sel_idx - 1]
            nav_l.info(f"← Época anterior: {prev_epoch}")
        if sel_idx < len(epoch_nums) - 1:
            next_epoch = epoch_nums[sel_idx + 1]
            nav_r.info(f"Época siguiente: {next_epoch} →")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — MÉTRICAS DETALLADAS (gráficas interactivas con matplotlib)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_metrics:
    log_path2 = os.path.join(config.LOGS_DIR, "training_log.csv")

    if not os.path.exists(log_path2):
        st.warning("No se encontró `logs/training_log.csv`.")
    else:
        df2 = pd.read_csv(log_path2)
        train_df = df2[df2["phase"] == "train"]
        val_df2  = df2[df2["phase"] == "val"]

        metric_options = {
            "Pérdida (Loss)":     "loss",
            "Pixel Accuracy":     "pixel_accuracy",
            "mIoU":               "mIoU",
            "Dice Score":         "mean_Dice",
            "DPA Promedio":       "mean_DPA",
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
            fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5),
                                     facecolor="#0f1117")
            if n == 1:
                axes = [axes]

            palette = {"train": "#60a5fa", "val": "#a78bfa"}
            for ax, label in zip(axes, selected_metrics):
                col = metric_options[label]
                ax.set_facecolor("#1a1f35")
                ax.tick_params(colors="#94a3b8")
                ax.spines["bottom"].set_color("#334155")
                ax.spines["left"].set_color("#334155")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

                if col in train_df.columns:
                    ax.plot(
                        train_df["epoch"], train_df[col],
                        label="Train", linewidth=2.2,
                        color=palette["train"], alpha=0.9,
                    )
                if col in val_df2.columns:
                    ax.plot(
                        val_df2["epoch"], val_df2[col],
                        label="Val", linewidth=2.2, linestyle="--",
                        color=palette["val"], alpha=0.9,
                    )
                ax.set_title(label, fontweight="bold", color="#e2e8f0", fontsize=11)
                ax.set_xlabel("Época", color="#64748b", fontsize=9)
                ax.legend(framealpha=0.2, labelcolor="#cbd5e1", fontsize=9)
                ax.grid(True, alpha=0.15, color="#334155")

            fig.tight_layout(pad=2)
            st.pyplot(fig)
            plt.close(fig)

        # Tabla estadísticas de resumen por fase
        st.markdown("---")
        st.markdown("#### 📋 Resumen Estadístico")
        summary_cols = ["loss", "pixel_accuracy", "mIoU", "mean_Dice", "mean_DPA"]
        avail_cols   = [c for c in summary_cols if c in df2.columns]

        tabs_phases = st.tabs(["🔵 Train", "🟣 Validación"])
        for phase, t in zip(["train", "val"], tabs_phases):
            with t:
                phase_df = df2[df2["phase"] == phase][avail_cols]
                stats_df = phase_df.describe().T[["mean", "min", "max", "std"]]
                stats_df.columns = ["Media", "Mínimo", "Máximo", "Desv. Estd."]
                stats_df = stats_df.map(lambda x: f"{x:.4f}")
                st.dataframe(stats_df, use_container_width=True)
