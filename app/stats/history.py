from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from statistics import mean, median
from typing import Any

from app.data.schema import EXTENDED_COLUMNS, NO_RESIDUE_CLASS
from app.stats.descriptive import display_class_name, parse_datetime


NO_DATA = "Sin dato"
UNREGISTERED = "No registrado"
ALL_OPTION = "Todos"
CONTEXTUALIZED_TYPE = "Contextualizados"
LEGACY_TYPE = "Historicos sin contexto"

TABLE_COLUMNS = [
    "ID",
    "Fecha y hora",
    "Menu",
    "Turno",
    "Fuente",
    "Checkpoint",
    "Clase predominante",
    "Residuo visual total",
    "Calidad",
    "Observaciones",
]


@dataclass(frozen=True)
class HistoryFilters:
    start_date: date | None = None
    end_date: date | None = None
    menu: str = ALL_OPTION
    turno: str = ALL_OPTION
    clase_predominante: str = ALL_OPTION
    fuente_imagen: str = ALL_OPTION
    residue_min: float | None = None
    residue_max: float | None = None
    include_unregistered: bool = True
    record_type: str = ALL_OPTION


def clean_text(value: Any, default: str = NO_DATA) -> str:
    text = " ".join(str(value or "").split())
    return text if text else default


def parse_percent(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number):
        return None
    return max(0.0, min(100.0, number))


def format_percent(value: Any) -> str:
    number = parse_percent(value)
    return "Sin datos" if number is None else f"{number:.2f}%"


def is_unregistered_value(value: Any) -> bool:
    return clean_text(value, UNREGISTERED).lower() in {"", "no registrado", "legacy", "desconocido", "sin dato"}


def is_legacy_history_record(row: dict[str, Any]) -> bool:
    source = clean_text(row.get("fuente_imagen"), "").lower()
    record_id = clean_text(row.get("id"), "")
    return source == "legacy" or record_id.startswith("legacy-")


def is_contextualized_history_record(row: dict[str, Any]) -> bool:
    return (
        not is_legacy_history_record(row)
        and not is_unregistered_value(row.get("menu"))
        and not is_unregistered_value(row.get("turno"))
    )


def prepare_history_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for row in rows:
        record = {column: clean_text(row.get(column), "") for column in EXTENDED_COLUMNS}
        parsed_datetime = parse_datetime(record.get("fecha_hora"))
        record["fecha_hora_dt"] = parsed_datetime
        record["fecha"] = parsed_datetime.date() if parsed_datetime else None
        record["residuo_visual_total_value"] = parse_percent(record.get("residuo_visual_total_pct"))
        record["fondo_value"] = parse_percent(record.get("fondo_pct"))
        record["arroz_value"] = parse_percent(record.get("arroz_pct"))
        record["papa_value"] = parse_percent(record.get("papa_pct"))
        record["pollo_value"] = parse_percent(record.get("pollo_pct"))
        record["salsa_value"] = parse_percent(record.get("salsa_pct"))
        record["legacy"] = is_legacy_history_record(record)
        record["contextualized"] = is_contextualized_history_record(record)
        record["menu_display"] = clean_text(record.get("menu"), UNREGISTERED)
        record["turno_display"] = clean_text(record.get("turno"), UNREGISTERED)
        record["clase_display"] = display_class_name(record.get("clase_predominante") or NO_RESIDUE_CLASS)
        prepared.append(record)
    return prepared


def option_values(records: list[dict[str, Any]], field: str, *, display_field: str | None = None) -> list[str]:
    values = []
    key = display_field or field
    for record in records:
        value = clean_text(record.get(key), "")
        if value:
            values.append(value)
    return [ALL_OPTION, *sorted(set(values))]


def residue_bounds(records: list[dict[str, Any]]) -> tuple[float, float]:
    values = [record["residuo_visual_total_value"] for record in records if record.get("residuo_visual_total_value") is not None]
    if not values:
        return 0.0, 100.0
    return float(min(values)), float(max(values))


def date_bounds(records: list[dict[str, Any]]) -> tuple[date | None, date | None]:
    values = sorted(record["fecha"] for record in records if record.get("fecha") is not None)
    if not values:
        return None, None
    return values[0], values[-1]


def filter_history_records(records: list[dict[str, Any]], filters: HistoryFilters) -> list[dict[str, Any]]:
    filtered = []
    for record in records:
        record_date = record.get("fecha")
        residue = record.get("residuo_visual_total_value")
        if filters.start_date and (record_date is None or record_date < filters.start_date):
            continue
        if filters.end_date and (record_date is None or record_date > filters.end_date):
            continue
        if filters.menu != ALL_OPTION and record.get("menu_display") != filters.menu:
            continue
        if filters.turno != ALL_OPTION and record.get("turno_display") != filters.turno:
            continue
        if filters.clase_predominante != ALL_OPTION and record.get("clase_display") != filters.clase_predominante:
            continue
        if filters.fuente_imagen != ALL_OPTION and clean_text(record.get("fuente_imagen"), NO_DATA) != filters.fuente_imagen:
            continue
        if filters.residue_min is not None and (residue is None or residue < filters.residue_min):
            continue
        if filters.residue_max is not None and (residue is None or residue > filters.residue_max):
            continue
        if not filters.include_unregistered and (
            is_unregistered_value(record.get("menu")) or is_unregistered_value(record.get("turno"))
        ):
            continue
        if filters.record_type == CONTEXTUALIZED_TYPE and not record.get("contextualized"):
            continue
        if filters.record_type == LEGACY_TYPE and not record.get("legacy"):
            continue
        filtered.append(record)
    return filtered


def most_frequent_class(records: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for record in records:
        label = clean_text(record.get("clase_display"), NO_DATA)
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return "Sin datos"
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def history_kpis(records: list[dict[str, Any]]) -> dict[str, Any]:
    values = [record["residuo_visual_total_value"] for record in records if record.get("residuo_visual_total_value") is not None]
    latest = max((record["fecha_hora_dt"] for record in records if record.get("fecha_hora_dt") is not None), default=None)
    return {
        "total": len(records),
        "contextualized": sum(1 for record in records if record.get("contextualized")),
        "legacy": sum(1 for record in records if record.get("legacy")),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "most_frequent_class": most_frequent_class(records),
        "latest": latest,
    }


def table_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        rows.append(
            {
                "ID": clean_text(record.get("id"), NO_DATA),
                "Fecha y hora": format_datetime(record.get("fecha_hora_dt"), record.get("fecha_hora")),
                "Menu": clean_text(record.get("menu_display"), UNREGISTERED),
                "Turno": clean_text(record.get("turno_display"), UNREGISTERED),
                "Fuente": clean_text(record.get("fuente_imagen"), NO_DATA),
                "Checkpoint": clean_text(record.get("checkpoint"), NO_DATA),
                "Clase predominante": clean_text(record.get("clase_display"), NO_DATA),
                "Residuo visual total": format_percent(record.get("residuo_visual_total_value")),
                "Calidad": clean_text(record.get("calidad_captura"), NO_DATA),
                "Observaciones": clean_text(record.get("observaciones"), NO_DATA),
            }
        )
    return rows


def format_datetime(value: datetime | None, fallback: Any = None) -> str:
    if value is not None:
        return value.strftime("%Y-%m-%d %H:%M")
    return clean_text(fallback, NO_DATA)


def detail_rows(record: dict[str, Any] | None) -> list[dict[str, str]]:
    if not record:
        return []
    return [
        {"Campo": "ID del analisis", "Valor": clean_text(record.get("id"), NO_DATA)},
        {"Campo": "Fecha y hora", "Valor": format_datetime(record.get("fecha_hora_dt"), record.get("fecha_hora"))},
        {"Campo": "Menu", "Valor": clean_text(record.get("menu_display"), UNREGISTERED)},
        {"Campo": "Turno", "Valor": clean_text(record.get("turno_display"), UNREGISTERED)},
        {"Campo": "Fuente", "Valor": clean_text(record.get("fuente_imagen"), NO_DATA)},
        {"Campo": "Checkpoint", "Valor": clean_text(record.get("checkpoint"), NO_DATA)},
        {"Campo": "Clase predominante", "Valor": clean_text(record.get("clase_display"), NO_DATA)},
        {"Campo": "Residuo visual total", "Valor": format_percent(record.get("residuo_visual_total_value"))},
        {"Campo": "Fondo", "Valor": format_percent(record.get("fondo_value"))},
        {"Campo": "Arroz", "Valor": format_percent(record.get("arroz_value"))},
        {"Campo": "Papa", "Valor": format_percent(record.get("papa_value"))},
        {"Campo": "Pollo", "Valor": format_percent(record.get("pollo_value"))},
        {"Campo": "Salsa", "Valor": format_percent(record.get("salsa_value"))},
        {"Campo": "Calidad de captura", "Valor": clean_text(record.get("calidad_captura"), NO_DATA)},
        {"Campo": "Observaciones", "Valor": clean_text(record.get("observaciones"), NO_DATA)},
    ]


def export_filtered_csv(records: list[dict[str, Any]]) -> bytes:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=EXTENDED_COLUMNS)
    writer.writeheader()
    for record in records:
        writer.writerow({column: clean_text(record.get(column), "") for column in EXTENDED_COLUMNS})
    return output.getvalue().encode("utf-8-sig")


def export_filename(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"historial_filtrado_{now.strftime('%Y%m%d_%H%M%S')}.csv"

