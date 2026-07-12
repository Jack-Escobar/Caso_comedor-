from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any


PERCENT_SCALE = "0-100"
RESIDUE_DENOMINATOR = (
    "Porcentaje sobre todos los pixeles de la mascara evaluada "
    "(imagen completa redimensionada a 256x256). No representa gramos ni kilogramos."
)

FOOD_PERCENT_FIELDS = ["arroz_pct", "papa_pct", "pollo_pct", "salsa_pct"]
ALL_PERCENT_FIELDS = ["fondo_pct", *FOOD_PERCENT_FIELDS, "residuo_visual_total_pct"]

EXTENDED_COLUMNS = [
    "id",
    "fecha_hora",
    "menu",
    "turno",
    "fuente_imagen",
    "imagen_id",
    "checkpoint",
    "modelo_version",
    "fondo_pct",
    "arroz_pct",
    "papa_pct",
    "pollo_pct",
    "salsa_pct",
    "clase_predominante",
    "residuo_visual_total_pct",
    "calidad_captura",
    "observaciones",
    "created_at",
]

LEGACY_COLUMNS = [
    "fecha_hora",
    "modelo",
    "fondo",
    "arroz",
    "papa",
    "pollo",
    "salsa",
    "total_comida_pct",
]

LEGACY_DEFAULTS = {
    "menu": "No registrado",
    "turno": "No registrado",
    "fuente_imagen": "legacy",
    "imagen_id": "",
    "checkpoint": "",
    "calidad_captura": "",
    "observaciones": "Registro migrado desde esquema anterior",
    "created_at": "",
}

NO_RESIDUE_CLASS = "sin_residuo_detectado"


class CsvSchemaError(ValueError):
    """Raised when a CSV row or schema is invalid."""


@dataclass(frozen=True)
class ValidationIssue:
    row_number: int
    message: str


def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def normalize_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def parse_percent(value: Any, field: str, *, missing_as_zero: bool = True) -> float:
    """Parse a percentage in the project's 0-100 scale."""
    if value is None or str(value).strip() == "":
        if missing_as_zero:
            return 0.0
        raise CsvSchemaError(f"{field} es requerido")

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CsvSchemaError(f"{field} debe ser numerico") from exc

    if not isfinite(number):
        raise CsvSchemaError(f"{field} no puede ser NaN ni infinito")
    if number < 0:
        raise CsvSchemaError(f"{field} no puede ser negativo")
    if number > 100:
        raise CsvSchemaError(f"{field} debe estar en escala 0-100")
    return round(number, 6)


def format_percent(value: Any, field: str, *, missing_as_zero: bool = True) -> str:
    number = parse_percent(value, field, missing_as_zero=missing_as_zero)
    return f"{number:.6f}".rstrip("0").rstrip(".") if number != 0 else "0"


def predominant_food_class(row: dict[str, Any]) -> str:
    values = {
        "arroz": parse_percent(row.get("arroz_pct", 0), "arroz_pct"),
        "papa": parse_percent(row.get("papa_pct", 0), "papa_pct"),
        "pollo": parse_percent(row.get("pollo_pct", 0), "pollo_pct"),
        "salsa": parse_percent(row.get("salsa_pct", 0), "salsa_pct"),
    }
    if all(value == 0 for value in values.values()):
        return NO_RESIDUE_CLASS
    return max(values, key=values.get)


def is_extended_header(fieldnames: list[str] | None) -> bool:
    return fieldnames == EXTENDED_COLUMNS


def is_legacy_header(fieldnames: list[str] | None) -> bool:
    return fieldnames == LEGACY_COLUMNS


def has_extended_columns(fieldnames: list[str] | None) -> bool:
    if fieldnames is None:
        return False
    return all(column in fieldnames for column in EXTENDED_COLUMNS)


def normalize_extended_row(row: dict[str, Any]) -> dict[str, str]:
    normalized = {column: normalize_text(row.get(column, "")) for column in EXTENDED_COLUMNS}
    for field in ALL_PERCENT_FIELDS:
        normalized[field] = format_percent(normalized.get(field), field)

    normalized["menu"] = normalize_text(normalized.get("menu"), "No registrado")
    normalized["turno"] = normalize_text(normalized.get("turno"), "No registrado")
    normalized["fuente_imagen"] = normalize_text(normalized.get("fuente_imagen"), "desconocido")
    normalized["clase_predominante"] = predominant_food_class(normalized)
    return normalized


def validate_extended_row(row: dict[str, Any]) -> dict[str, str]:
    missing = [column for column in EXTENDED_COLUMNS if column not in row]
    if missing:
        raise CsvSchemaError(f"Columnas faltantes: {', '.join(missing)}")

    normalized = normalize_extended_row(row)
    if not normalized["id"]:
        raise CsvSchemaError("id es requerido")
    if not normalized["fecha_hora"]:
        raise CsvSchemaError("fecha_hora es requerido")
    return normalized
