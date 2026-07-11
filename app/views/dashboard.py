from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from app.data import PredictionCsvRepository
from app.stats.descriptive import (
    FOOD_CLASSES,
    average_by_food_class,
    compare_current_previous_periods,
    count_summary,
    daily_series,
    descriptive_stats,
    evidence_state,
    filter_records,
    limited_interpretation,
    predominant_class,
    predominant_frequency,
    prepare_records,
)

try:
    import plotly.express as px
except ModuleNotFoundError:  # pragma: no cover - exercised in environments without plotly
    px = None


CARD_COLORS = {
    "blue": "#1d4ed8",
    "teal": "#0f766e",
    "amber": "#b45309",
    "green": "#15803d",
    "slate": "#334155",
}


def _fmt_pct(value: float | None) -> str:
    return "Sin datos" if value is None else f"{value:.2f}%"


def _fmt_date(value: Any) -> str:
    if value is None:
        return "Sin fecha"
    return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "strftime") else str(value)


def _metric_card(label: str, value: str, help_text: str, color: str = "#1d4ed8") -> None:
    st.markdown(
        f"""
        <div style="border:1px solid rgba(15,23,42,.12);border-radius:8px;padding:14px 16px;
                    background:#ffffff;margin-bottom:10px;min-height:112px;">
            <div style="font-size:.78rem;color:#64748b;text-transform:uppercase;font-weight:700;">
                {label}
            </div>
            <div style="font-size:1.65rem;line-height:1.15;font-weight:800;color:{color};margin-top:8px;">
                {value}
            </div>
            <div style="font-size:.82rem;color:#64748b;margin-top:8px;">
                {help_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _available_values(records: list[dict[str, Any]], field: str) -> list[str]:
    values = sorted({str(row.get(field, "")) for row in records if str(row.get(field, "")).strip()})
    return ["Todos", *values]


def _date_bounds(records: list[dict[str, Any]]) -> tuple[date | None, date | None]:
    dates = sorted(row["fecha"] for row in records if row.get("fecha") is not None)
    if not dates:
        return None, None
    return dates[0], dates[-1]


def _render_bar(title: str, data: pd.DataFrame, x: str, y: str, y_label: str) -> None:
    st.markdown(f"#### {title}")
    if data.empty:
        st.info("No hay datos suficientes para este grafico.")
        return
    if px is not None:
        fig = px.bar(data, x=x, y=y, text=y, labels={x: "", y: y_label})
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=24, b=20), yaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(data.set_index(x)[y])


def _render_line(title: str, data: pd.DataFrame) -> None:
    st.markdown(f"#### {title}")
    if data.empty:
        st.info("No hay fechas validas para construir una tendencia.")
        return
    if px is not None:
        fig = px.line(
            data,
            x="fecha",
            y="residuo_visual_promedio",
            markers=True,
            labels={"fecha": "Fecha", "residuo_visual_promedio": "Residuo visual promedio (%)"},
        )
        fig.update_layout(height=320, margin=dict(l=20, r=20, t=24, b=20), yaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(data.set_index("fecha")["residuo_visual_promedio"])


def _render_period_comparison(records: list[dict[str, Any]]) -> None:
    st.markdown("#### Comparacion de periodos")
    comparison = compare_current_previous_periods(records, days=7)
    data = pd.DataFrame(
        [
            {"Periodo": "Anterior", "Residuo visual promedio": comparison.previous_value, "n": comparison.previous_n},
            {"Periodo": "Actual", "Residuo visual promedio": comparison.current_value, "n": comparison.current_n},
        ]
    ).dropna(subset=["Residuo visual promedio"])
    if data.empty:
        st.info("No hay datos en ambos periodos de siete dias para comparar.")
        return
    if px is not None:
        fig = px.bar(
            data,
            x="Periodo",
            y="Residuo visual promedio",
            text="n",
            labels={"Residuo visual promedio": "Residuo visual promedio (%)"},
        )
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=24, b=20), yaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(data.set_index("Periodo")["Residuo visual promedio"])

    if comparison.absolute_difference is None:
        st.caption("La diferencia no se calcula cuando falta uno de los periodos.")
    elif comparison.previous_was_zero:
        st.caption(
            f"Diferencia actual vs anterior: {comparison.absolute_difference:.2f} puntos porcentuales. "
            "No se calcula porcentaje de cambio porque el periodo anterior fue cero."
        )
    else:
        st.caption(
            f"Diferencia actual vs anterior: {comparison.absolute_difference:.2f} puntos porcentuales "
            f"({comparison.percentage_change:.2f}% relativo)."
        )


def _render_empty_state(records: list[dict[str, Any]], summary: dict[str, int]) -> None:
    if not records:
        st.info(
            "Todavia no existen registros de analisis. Abra la pestana Nuevo Analisis para registrar la primera bandeja."
        )
        return
    if summary["legacy"] == summary["total"] and summary["total"] > 0:
        st.warning(
            "Historial tecnico/legacy: referencia global sin menu ni turno para decisiones operativas."
        )


def render_dashboard(repository: PredictionCsvRepository | None = None) -> None:
    repository = repository or PredictionCsvRepository(Path(config.PREDICTIONS_LOG_CSV))
    try:
        raw_rows = repository.export_records()
    except Exception as exc:
        st.error(f"No se pudo leer el repositorio de predicciones: {exc}")
        raw_rows = []

    records = prepare_records(raw_rows)
    summary_all = count_summary(records)

    st.markdown("## Panel Ejecutivo")
    st.caption(
        "Proporcion visual estimada. No representa gramos, kilogramos ni significancia estadistica."
    )

    _render_empty_state(records, summary_all)

    min_date, max_date = _date_bounds(records)
    with st.container():
        st.markdown("### Filtros")
        f1, f2, f3, f4 = st.columns([1.3, 1, 1, 1])
        with f1:
            if min_date and max_date:
                selected_range = st.date_input(
                    "Rango de fechas",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    key="dashboard_date_range",
                )
            else:
                selected_range = None
                st.caption("Sin fechas disponibles.")
        with f2:
            selected_menu = st.selectbox("Menu", _available_values(records, "menu"), key="dashboard_menu")
        with f3:
            selected_turno = st.selectbox("Turno", _available_values(records, "turno"), key="dashboard_turno")
        with f4:
            include_unregistered = st.checkbox("Incluir No registrado", value=True, key="dashboard_include_unregistered")

    start_date = end_date = None
    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    elif isinstance(selected_range, date):
        start_date = end_date = selected_range

    filtered = filter_records(
        records,
        start_date=start_date,
        end_date=end_date,
        menu=selected_menu,
        turno=selected_turno,
        include_unregistered=include_unregistered,
    )
    summary_filtered = count_summary(filtered)
    stats = descriptive_stats(filtered)
    dominant, support = predominant_class(filtered)
    latest = max((row["fecha_hora"] for row in filtered if row.get("fecha_hora") is not None), default=None)
    evidence = evidence_state(
        stats["n"],
        config.EVIDENCE_INSUFFICIENT_THRESHOLD,
        config.EVIDENCE_OPERATIVE_THRESHOLD,
    )

    st.caption(f"Registros filtrados: {summary_filtered['total']} de {summary_all['total']}.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Total de analisis", str(summary_filtered["total"]), "Registros con porcentajes validos.", CARD_COLORS["blue"])
    with k2:
        _metric_card(
            "Contextualizados",
            str(summary_filtered["contextualized"]),
            "Con menu y turno validos.",
            CARD_COLORS["teal"],
        )
    with k3:
        _metric_card("Promedio visual", _fmt_pct(stats["mean"]), f"n={stats['n']} registros.", CARD_COLORS["amber"])
    with k4:
        _metric_card("Mediana visual", _fmt_pct(stats["median"]), "Area visual residual detectada.", CARD_COLORS["green"])

    k5, k6, k7, k8 = st.columns(4)
    with k5:
        _metric_card("Predominante", dominant, f"Sustento: {support} observaciones.", CARD_COLORS["blue"])
    with k6:
        _metric_card("Ultimo analisis", _fmt_date(latest), "Segun fecha_hora registrada.", CARD_COLORS["slate"])
    with k7:
        _metric_card("Estado evidencia", evidence["status"], "Umbral operativo provisional.", CARD_COLORS["teal"])
    with k8:
        _metric_card("Registros legacy", str(summary_filtered["legacy"]), "No se atribuyen a menu o turno.", CARD_COLORS["amber"])

    st.info(
        "Los umbrales de evidencia son provisionales: "
        f"<{config.EVIDENCE_INSUFFICIENT_THRESHOLD} evidencia insuficiente, "
        f"{config.EVIDENCE_INSUFFICIENT_THRESHOLD}-{config.EVIDENCE_OPERATIVE_THRESHOLD - 1} tendencia preliminar, "
        f">={config.EVIDENCE_OPERATIVE_THRESHOLD} evidencia operativa. "
        "No equivalen a significancia estadistica."
    )

    if not filtered:
        st.info("Los filtros actuales no tienen registros. Ajuste fecha, menu, turno o la inclusion de No registrado.")
        return

    interp = limited_interpretation(
        filtered,
        config.EVIDENCE_INSUFFICIENT_THRESHOLD,
        config.EVIDENCE_OPERATIVE_THRESHOLD,
    )
    if evidence["level"] == "low":
        st.warning(interp)
    elif evidence["level"] == "medium":
        st.info(interp)
    else:
        st.success(interp)

    food_avg = average_by_food_class(filtered)
    food_df = pd.DataFrame(
        [{"Clase": name, "Promedio visual": food_avg[name], "n": stats["n"]} for name in FOOD_CLASSES]
    )
    freq = predominant_frequency(filtered)
    freq_df = pd.DataFrame(
        [{"Clase predominante": name, "Frecuencia": count} for name, count in freq.items() if count > 0]
    )
    daily_df = pd.DataFrame(daily_series(filtered))

    g1, g2 = st.columns(2)
    with g1:
        _render_bar("Promedio por alimento", food_df, "Clase", "Promedio visual", "Area visual promedio (%)")
    with g2:
        st.markdown("#### Distribucion de clases predominantes")
        if freq_df.empty:
            st.info("No hay clases predominantes para mostrar.")
        elif px is not None:
            fig = px.bar(freq_df, x="Clase predominante", y="Frecuencia", text="Frecuencia")
            fig.update_layout(height=320, margin=dict(l=20, r=20, t=24, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(freq_df.set_index("Clase predominante")["Frecuencia"])

    g3, g4 = st.columns(2)
    with g3:
        _render_line("Tendencia diaria del residuo visual", daily_df)
    with g4:
        _render_period_comparison(filtered)

    with st.expander("Detalle descriptivo"):
        detail = pd.DataFrame(
            [
                {"Metrica": "n", "Valor": stats["n"]},
                {"Metrica": "media", "Valor": stats["mean"]},
                {"Metrica": "mediana", "Valor": stats["median"]},
                {"Metrica": "desviacion estandar", "Valor": stats["std"]},
                {"Metrica": "minimo", "Valor": stats["min"]},
                {"Metrica": "maximo", "Valor": stats["max"]},
                {"Metrica": "cuartil 1", "Valor": stats["q1"]},
                {"Metrica": "cuartil 3", "Valor": stats["q3"]},
            ]
        )
        st.dataframe(detail, hide_index=True, use_container_width=True)
