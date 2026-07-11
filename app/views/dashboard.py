from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from app.data import PredictionCsvRepository
from app.stats.descriptive import (
    count_summary,
    descriptive_stats,
    display_class_name,
    evidence_state,
    filter_records,
    group_average,
    limited_interpretation,
    period_comparison_summary,
    predominant_class,
    predominant_distribution_summary,
    prepare_records,
    relative_food_participation,
    sorted_food_averages,
    trend_summary,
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
INCLUDE_UNREGISTERED_DEFAULT = False


def _fmt_pct(value: float | None) -> str:
    return "Sin datos" if value is None else f"{value:.2f}%"


def _fmt_date(value: Any) -> str:
    if value is None:
        return "Sin fecha"
    return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "strftime") else str(value)


def _food_color_map() -> dict[str, str]:
    return dict(getattr(config, "FOOD_CLASS_COLOR_MAP", {}))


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


def _plot_bar(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    y_label: str,
    text_template: str = "%{text:.2f}",
    color: str | None = None,
    color_map: dict[str, str] | None = None,
    integer_y: bool = False,
    hover_data: list[str] | None = None,
    height: int = 320,
) -> None:
    if px is not None:
        fig = _build_bar_figure(
            data,
            x=x,
            y=y,
            y_label=y_label,
            text_template=text_template,
            color=color,
            color_map=color_map,
            integer_y=integer_y,
            hover_data=hover_data,
            height=height,
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.bar_chart(data.set_index(x)[y])


def _build_bar_figure(
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    y_label: str,
    text_template: str = "%{text:.2f}",
    color: str | None = None,
    color_map: dict[str, str] | None = None,
    integer_y: bool = False,
    hover_data: list[str] | None = None,
    height: int = 320,
):
    fig = px.bar(
        data,
        x=x,
        y=y,
        text=y,
        color=color,
        color_discrete_map=color_map,
        labels={x: "", y: y_label},
        hover_data=hover_data,
    )
    fig.update_traces(texttemplate=text_template, textposition="outside")
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=24, b=20), showlegend=False)
    fig.update_yaxes(rangemode="tozero")
    if integer_y:
        fig.update_yaxes(dtick=1, tickformat="d")
    else:
        fig.update_yaxes(ticksuffix="%")
    return fig


def _food_average_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    data = pd.DataFrame(sorted_food_averages(records))
    if not data.empty:
        data["color_key"] = data["clase"]
    return data


def _build_trend_figure(data: pd.DataFrame):
    fig = px.line(
        data,
        x="fecha_label",
        y="residuo_visual_promedio",
        markers=True,
        labels={"fecha_label": "Fecha", "residuo_visual_promedio": "Residuo visual promedio (%)"},
        hover_data={"n": True, "fecha": True, "fecha_label": False},
    )
    category_order = data["fecha_label"].tolist()
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=24, b=20))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=category_order)
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    return fig


def _period_comparison_dataframe(summary: dict[str, Any]) -> pd.DataFrame | None:
    if summary.get("kind") != "chart":
        return None
    comparison = summary["comparison"]
    return pd.DataFrame(
        [
            {"Periodo": "Anterior", "Residuo visual promedio": comparison.previous_value, "n": comparison.previous_n},
            {"Periodo": "Actual", "Residuo visual promedio": comparison.current_value, "n": comparison.current_n},
        ]
    )


def _render_food_chart(records: list[dict[str, Any]]) -> None:
    st.markdown("#### Promedio por alimento")
    mode = st.radio(
        "Denominador",
        ["Area respecto a la imagen", "Participacion dentro del alimento detectado"],
        horizontal=True,
        key="dashboard_food_denominator",
    )
    st.caption(
        "Los porcentajes describen area visual estimada. No representan gramos, peso ni cantidad servida."
    )

    if mode == "Area respecto a la imagen":
        data = _food_average_dataframe(records)
        if data.empty or float(data["area_visual_pct"].sum()) <= 0:
            st.info("Sin alimento detectado en los registros filtrados.")
            return
        st.caption(f"n={len(records)} registros. Unidad: % del area visual de la imagen evaluada.")
        _plot_bar(
            data,
            x="etiqueta",
            y="area_visual_pct",
            y_label="% del area visual de la imagen evaluada",
            color="color_key",
            color_map=_food_color_map(),
            hover_data=["n"],
        )
        return

    summary = relative_food_participation(records)
    if summary["kind"] == "empty":
        st.info(summary["message"])
        return
    data = pd.DataFrame(summary["items"])
    data["color_key"] = data["clase"]
    st.caption(
        f"n={summary['n']} registros. Participacion relativa entre las cuatro clases de alimento detectadas."
    )
    _plot_bar(
        data,
        x="etiqueta",
        y="participacion_pct",
        y_label="% dentro del alimento visualmente detectado",
        color="color_key",
        color_map=_food_color_map(),
        hover_data=["n", "area_visual_pct"],
    )


def _render_distribution(records: list[dict[str, Any]]) -> None:
    st.markdown("#### Clases predominantes")
    summary = predominant_distribution_summary(records)
    if summary["kind"] == "empty":
        st.info(summary["message"])
        return
    if summary["kind"] == "single":
        _metric_card("Clase predominante", summary["items"][0]["etiqueta"], summary["message"], CARD_COLORS["blue"])
        return
    data = pd.DataFrame(summary["items"])
    data["color_key"] = data["clase"]
    st.caption(f"n={summary['n']} registros. Frecuencia absoluta por clase predominante.")
    _plot_bar(
        data,
        x="etiqueta",
        y="frecuencia",
        y_label="Frecuencia",
        text_template="%{text:.0f}",
        color="color_key",
        color_map=_food_color_map(),
        integer_y=True,
    )


def _render_trend(records: list[dict[str, Any]]) -> None:
    st.markdown("#### Tendencia diaria del residuo visual")
    summary = trend_summary(records)
    if summary["kind"] == "empty":
        st.info(summary["message"])
        return
    if summary["kind"] == "single":
        value = _fmt_pct(summary["series"][0]["residuo_visual_promedio"])
        _metric_card("Un dia con datos", value, summary["message"], CARD_COLORS["slate"])
        return
    data = pd.DataFrame(summary["series"])
    st.caption(f"n={summary['n']} registros agrupados en {summary['days']} dias.")
    if px is not None:
        st.plotly_chart(_build_trend_figure(data), width="stretch")
    else:
        st.line_chart(data.set_index("fecha_label")["residuo_visual_promedio"])


def _render_period_comparison(records: list[dict[str, Any]]) -> None:
    st.markdown("#### Comparacion de periodos")
    summary = period_comparison_summary(records, days=7)
    comparison = summary["comparison"]
    if summary["kind"] == "empty":
        st.info(summary["message"])
        return
    if summary["kind"] == "current_only":
        _metric_card(
            "Periodo actual",
            _fmt_pct(comparison.current_value),
            f"{summary['message']} n actual={comparison.current_n}.",
            CARD_COLORS["slate"],
        )
        return

    data = _period_comparison_dataframe(summary)
    if data is None:
        st.info(summary["message"])
        return
    _plot_bar(
        data,
        x="Periodo",
        y="Residuo visual promedio",
        y_label="Residuo visual promedio (%)",
        color="Periodo",
        color_map={"Anterior": "#94a3b8", "Actual": "#1d4ed8"},
        hover_data=["n"],
        height=300,
    )
    if comparison.previous_was_zero:
        st.caption(
            f"{summary['message']} No se calcula porcentaje relativo porque el periodo anterior fue cero. "
            f"Anterior n={comparison.previous_n}; actual n={comparison.current_n}."
        )
    else:
        st.caption(
            f"{summary['message']} Cambio relativo: {comparison.percentage_change:.2f}%. "
            f"Anterior n={comparison.previous_n}; actual n={comparison.current_n}."
        )


def _render_group_average(title: str, records: list[dict[str, Any]], field: str) -> None:
    st.markdown(f"#### {title}")
    summary = group_average(records, field)
    if summary["kind"] == "empty":
        st.info(summary["message"])
        return
    if summary["kind"] == "single":
        item = summary["items"][0]
        _metric_card(str(item[field]), _fmt_pct(item["promedio"]), summary["message"], CARD_COLORS["teal"])
        return
    data = pd.DataFrame(summary["items"])
    _plot_bar(
        data,
        x=field,
        y="promedio",
        y_label="Residuo visual promedio (%)",
        color=field,
        hover_data=["mediana", "n"],
        height=300,
    )


def _render_empty_state(records: list[dict[str, Any]], summary: dict[str, int]) -> None:
    if not records:
        st.info(
            "Todavia no existen registros de analisis. Abra la pestana Nuevo Analisis para registrar la primera bandeja."
        )
        return
    if summary["legacy"] == summary["total"] and summary["total"] > 0:
        st.warning(
            "Historial tecnico sin contexto operativo: referencia global sin menu ni turno para decisiones operativas."
        )


def _render_legacy_notice(summary_all: dict[str, int], include_unregistered: bool) -> None:
    if summary_all["legacy"] == 0:
        return
    if include_unregistered:
        st.info(
            f"Se incluyen {summary_all['legacy']} registros historicos sin contexto operativo como referencia tecnica."
        )
    else:
        st.warning(
            f"{summary_all['legacy']} registros historicos sin menu ni turno estan excluidos por defecto del panel operativo."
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
            include_unregistered = st.checkbox(
                "Incluir No registrado",
                value=INCLUDE_UNREGISTERED_DEFAULT,
                key="dashboard_include_unregistered",
            )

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
    _render_legacy_notice(summary_all, include_unregistered)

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
        _metric_card("Predominante", display_class_name(dominant), f"Sustento: {support} observaciones.", CARD_COLORS["blue"])
    with k6:
        _metric_card("Ultimo analisis", _fmt_date(latest), "Segun fecha_hora registrada.", CARD_COLORS["slate"])
    with k7:
        _metric_card("Estado evidencia", evidence["status"], "Umbral operativo provisional.", CARD_COLORS["teal"])
    with k8:
        _metric_card(
            "Sin contexto operativo",
            str(summary_all["legacy"]),
            "Total historico no atribuido a menu o turno.",
            CARD_COLORS["amber"],
        )

    st.info(
        "Los umbrales de evidencia son provisionales: "
        f"<{config.EVIDENCE_INSUFFICIENT_THRESHOLD} evidencia insuficiente, "
        f"{config.EVIDENCE_INSUFFICIENT_THRESHOLD}-{config.EVIDENCE_OPERATIVE_THRESHOLD - 1} tendencia preliminar, "
        f">={config.EVIDENCE_OPERATIVE_THRESHOLD} evidencia operativa. "
        "No equivalen a significancia estadistica."
    )

    if not filtered:
        st.info(
            "No hay registros contextualizados para los filtros seleccionados. "
            "Puede incluir registros historicos sin menu ni turno para una referencia tecnica."
        )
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

    g1, g2 = st.columns(2)
    with g1:
        _render_food_chart(filtered)
    with g2:
        _render_distribution(filtered)

    g3, g4 = st.columns(2)
    with g3:
        _render_trend(filtered)
    with g4:
        _render_period_comparison(filtered)

    g5, g6 = st.columns(2)
    with g5:
        _render_group_average("Promedio por menu", filtered, "menu")
    with g6:
        _render_group_average("Promedio por turno", filtered, "turno")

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
        st.dataframe(detail, hide_index=True, width="stretch")
