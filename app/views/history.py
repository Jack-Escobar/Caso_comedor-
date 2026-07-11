from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from app.data import PredictionCsvRepository
from app.stats.history import (
    ALL_OPTION,
    CONTEXTUALIZED_TYPE,
    LEGACY_TYPE,
    HistoryFilters,
    clean_text,
    date_bounds,
    detail_rows,
    export_filtered_csv,
    export_filename,
    filter_history_records,
    format_datetime,
    format_percent,
    history_kpis,
    option_values,
    prepare_history_records,
    residue_bounds,
    table_rows,
)


FILTER_KEYS = [
    "history_date_range",
    "history_menu",
    "history_turno",
    "history_class",
    "history_source",
    "history_residue_range",
    "history_include_unregistered",
    "history_record_type",
    "history_selected_record",
]


def _metric_card(label: str, value: str, help_text: str) -> None:
    st.markdown(
        f"""
        <div style="border:1px solid rgba(15,23,42,.12);border-radius:8px;padding:12px 14px;
                    background:#ffffff;margin-bottom:10px;min-height:102px;">
            <div style="font-size:.75rem;color:#64748b;text-transform:uppercase;font-weight:700;">
                {label}
            </div>
            <div style="font-size:1.35rem;line-height:1.15;font-weight:800;color:#1d4ed8;margin-top:8px;">
                {value}
            </div>
            <div style="font-size:.8rem;color:#64748b;margin-top:8px;">
                {help_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)
    st.rerun()


def _date_selection(records: list[dict[str, Any]]) -> tuple[date | None, date | None]:
    min_date, max_date = date_bounds(records)
    if not min_date or not max_date:
        st.caption("Sin fechas disponibles.")
        return None, None
    selected = st.date_input(
        "Rango de fechas",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="history_date_range",
    )
    if isinstance(selected, tuple) and len(selected) == 2:
        return selected
    if isinstance(selected, date):
        return selected, selected
    return min_date, max_date


def _residue_selection(records: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    min_value, max_value = residue_bounds(records)
    if min_value == max_value:
        st.caption(f"Residuo visual total disponible: {min_value:.2f}%.")
        return min_value, max_value
    selected = st.slider(
        "Rango de residuo visual total (%)",
        min_value=float(min_value),
        max_value=float(max_value),
        value=(float(min_value), float(max_value)),
        step=0.01,
        key="history_residue_range",
    )
    return float(selected[0]), float(selected[1])


def _build_filters(records: list[dict[str, Any]]) -> HistoryFilters:
    with st.container():
        st.markdown("### Filtros")
        c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
        with c1:
            start_date, end_date = _date_selection(records)
        with c2:
            menu = st.selectbox("Menu", option_values(records, "menu_display"), key="history_menu")
        with c3:
            turno = st.selectbox("Turno", option_values(records, "turno_display"), key="history_turno")
        with c4:
            clase = st.selectbox(
                "Clase predominante",
                option_values(records, "clase_display"),
                key="history_class",
            )

        c5, c6, c7, c8 = st.columns([1, 1.4, 1, 1])
        with c5:
            fuente = st.selectbox("Fuente", option_values(records, "fuente_imagen"), key="history_source")
        with c6:
            residue_min, residue_max = _residue_selection(records)
        with c7:
            include_unregistered = st.checkbox(
                "Incluir No registrado",
                value=True,
                key="history_include_unregistered",
            )
        with c8:
            record_type = st.selectbox(
                "Tipo de registro",
                [ALL_OPTION, CONTEXTUALIZED_TYPE, LEGACY_TYPE],
                key="history_record_type",
            )

        if st.button("Restablecer filtros", key="history_reset_filters"):
            _reset_filters()

    return HistoryFilters(
        start_date=start_date,
        end_date=end_date,
        menu=menu,
        turno=turno,
        clase_predominante=clase,
        fuente_imagen=fuente,
        residue_min=residue_min,
        residue_max=residue_max,
        include_unregistered=include_unregistered,
        record_type=record_type,
    )


def _render_kpis(records: list[dict[str, Any]]) -> None:
    kpis = history_kpis(records)
    latest = format_datetime(kpis["latest"]) if kpis["latest"] else "Sin datos"
    cards = [
        ("Registros filtrados", str(kpis["total"]), "Analisis visibles con los filtros actuales."),
        ("Contextualizados", str(kpis["contextualized"]), "Con menu y turno registrados."),
        ("Historicos sin contexto", str(kpis["legacy"]), "Sin menu o turno operativo."),
        ("Promedio visual", format_percent(kpis["mean"]), "Area visual residual detectada."),
        ("Mediana", format_percent(kpis["median"]), "Valor central del subconjunto."),
        ("Minimo", format_percent(kpis["min"]), "Menor residuo visual total."),
        ("Maximo", format_percent(kpis["max"]), "Mayor residuo visual total."),
        ("Clase mas frecuente", clean_text(kpis["most_frequent_class"], "Sin datos"), f"Ultimo: {latest}."),
    ]
    cols = st.columns(4)
    for index, (label, value, help_text) in enumerate(cards):
        with cols[index % 4]:
            _metric_card(label, value, help_text)


def _render_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = table_rows(records)
    data = pd.DataFrame(rows)
    st.markdown("### Tabla de historial")
    if data.empty:
        st.info("No se encontraron registros para los filtros seleccionados. Restablece filtros para volver a ver el historial completo.")
        return data
    st.dataframe(data, hide_index=True, width="stretch")
    return data


def _render_detail(records: list[dict[str, Any]]) -> None:
    st.markdown("### Detalle del registro")
    if not records:
        st.info("Selecciona otro filtro para ver el detalle de un registro.")
        return

    options = [clean_text(record.get("id"), "Sin ID") for record in records]
    selected_id = st.selectbox("Seleccionar analisis", options, key="history_selected_record")
    selected = next((record for record in records if clean_text(record.get("id"), "Sin ID") == selected_id), None)
    details = pd.DataFrame(detail_rows(selected))
    st.dataframe(details, hide_index=True, width="stretch")


def _render_export(records: list[dict[str, Any]]) -> None:
    st.markdown("### Exportacion")
    if not records:
        st.info("No hay registros filtrados para exportar.")
        st.download_button(
            "Exportar CSV filtrado",
            data=b"",
            file_name=export_filename(),
            mime="text/csv",
            disabled=True,
        )
        return

    st.caption(f"Se exportaran {len(records)} registros filtrados. El CSV original no se modifica.")
    st.download_button(
        "Exportar CSV filtrado",
        data=export_filtered_csv(records),
        file_name=export_filename(),
        mime="text/csv",
        key="history_export_filtered_csv",
    )


def render_history(repository: PredictionCsvRepository | None = None) -> None:
    repository = repository or PredictionCsvRepository(Path(config.PREDICTIONS_LOG_CSV))

    st.markdown("## Historial Avanzado")
    st.caption(
        "Consulta de solo lectura. Los porcentajes son proporcion visual estimada, no gramos ni kilogramos."
    )

    try:
        rows = repository.export_records()
    except Exception as exc:
        st.error(f"No se pudo leer el historial de analisis: {exc}")
        rows = []

    records = prepare_history_records(rows)
    if not records:
        st.info("Aun no existen registros de analisis. Cuando se guarden resultados apareceran aqui.")
        return

    filters = _build_filters(records)
    filtered = filter_history_records(records, filters)

    st.caption(f"Mostrando {len(filtered)} de {len(records)} registros del historial.")
    _render_kpis(filtered)
    _render_table(filtered)
    _render_detail(filtered)
    _render_export(filtered)

