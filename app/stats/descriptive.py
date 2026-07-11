from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite, sqrt
from statistics import mean, median
from typing import Any


FOOD_CLASSES = ("arroz", "papa", "pollo", "salsa")
NO_RESIDUE_CLASS = "sin_residuo_detectado"
UNREGISTERED_VALUES = {"", "No registrado", "no registrado", "legacy", "desconocido"}
INSUFFICIENT_THRESHOLD = 10
OPERATIVE_THRESHOLD = 20


@dataclass(frozen=True)
class PeriodComparison:
    current_value: float | None
    previous_value: float | None
    absolute_difference: float | None
    percentage_change: float | None
    current_n: int
    previous_n: int
    previous_was_zero: bool


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def parse_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number) or number < 0 or number > 100:
        return None
    return number


def parse_datetime(value: Any) -> datetime | None:
    text = normalize_text(value)
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(text.replace("Z", ""), fmt)
            return parsed
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", ""))
    except ValueError:
        return None


def is_unregistered(value: Any) -> bool:
    return normalize_text(value) in UNREGISTERED_VALUES


def is_legacy_record(row: dict[str, Any]) -> bool:
    return normalize_text(row.get("fuente_imagen")).lower() == "legacy" or normalize_text(row.get("id")).startswith("legacy-")


def row_to_record(row: dict[str, Any]) -> dict[str, Any] | None:
    total = parse_float(row.get("residuo_visual_total_pct"))
    if total is None:
        return None
    foods = {}
    for class_name in FOOD_CLASSES:
        value = parse_float(row.get(f"{class_name}_pct"))
        if value is None:
            value = 0.0
        foods[class_name] = value

    fecha = parse_datetime(row.get("fecha_hora"))
    menu = normalize_text(row.get("menu")) or "No registrado"
    turno = normalize_text(row.get("turno")) or "No registrado"
    legacy = is_legacy_record(row)
    contextualized = not legacy and not is_unregistered(menu) and not is_unregistered(turno)

    predominant = predominant_from_food_values(foods)
    return {
        "id": normalize_text(row.get("id")),
        "fecha_hora": fecha,
        "fecha": fecha.date() if fecha else None,
        "menu": menu,
        "turno": turno,
        "fuente_imagen": normalize_text(row.get("fuente_imagen")),
        "legacy": legacy,
        "contextualized": contextualized,
        "operational": contextualized,
        "residuo_visual_total_pct": total,
        "clase_predominante": predominant,
        **{f"{name}_pct": foods[name] for name in FOOD_CLASSES},
    }


def prepare_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        record = row_to_record(row)
        if record is not None:
            records.append(record)
    return records


def count_summary(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "total": len(records),
        "legacy": sum(1 for row in records if row.get("legacy")),
        "contextualized": sum(1 for row in records if row.get("contextualized")),
        "operational": sum(1 for row in records if row.get("operational")),
    }


def values_for(records: list[dict[str, Any]], field: str) -> list[float]:
    values = []
    for row in records:
        value = parse_float(row.get(field))
        if value is not None:
            values.append(value)
    return values


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def descriptive_stats(records: list[dict[str, Any]], field: str = "residuo_visual_total_pct") -> dict[str, float | int | None]:
    values = values_for(records, field)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "q1": None, "q3": None}
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / n
    return {
        "n": n,
        "mean": avg,
        "median": median(values),
        "std": sqrt(variance),
        "min": min(values),
        "max": max(values),
        "q1": percentile(values, 0.25),
        "q3": percentile(values, 0.75),
    }


def predominant_from_food_values(values: dict[str, float]) -> str:
    if all(values.get(name, 0.0) == 0 for name in FOOD_CLASSES):
        return NO_RESIDUE_CLASS
    max_value = max(values.get(name, 0.0) for name in FOOD_CLASSES)
    tied = [name for name in FOOD_CLASSES if values.get(name, 0.0) == max_value]
    return sorted(tied)[0]


def predominant_class(records: list[dict[str, Any]]) -> tuple[str, int]:
    averages = average_by_food_class(records)
    if not averages or all(value == 0 for value in averages.values()):
        return NO_RESIDUE_CLASS, len(records)
    max_value = max(averages.values())
    tied = [name for name, value in averages.items() if value == max_value]
    return sorted(tied)[0], len(records)


def predominant_frequency(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {name: 0 for name in (*FOOD_CLASSES, NO_RESIDUE_CLASS)}
    for row in records:
        cls = normalize_text(row.get("clase_predominante")) or NO_RESIDUE_CLASS
        if cls not in counts:
            counts[cls] = 0
        counts[cls] += 1
    return counts


def average_by_food_class(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {name: 0.0 for name in FOOD_CLASSES}
    return {
        name: mean(values_for(records, f"{name}_pct")) if values_for(records, f"{name}_pct") else 0.0
        for name in FOOD_CLASSES
    }


def daily_series(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[date, list[dict[str, Any]]] = {}
    for row in records:
        day = row.get("fecha")
        if day is None:
            continue
        grouped.setdefault(day, []).append(row)

    series = []
    for day in sorted(grouped):
        stats = descriptive_stats(grouped[day])
        series.append({"fecha": day, "n": stats["n"], "residuo_visual_promedio": stats["mean"]})
    return series


def filter_records(
    records: list[dict[str, Any]],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    menu: str | None = None,
    turno: str | None = None,
    include_unregistered: bool = True,
) -> list[dict[str, Any]]:
    filtered = []
    for row in records:
        row_date = row.get("fecha")
        if start_date and row_date and row_date < start_date:
            continue
        if end_date and row_date and row_date > end_date:
            continue
        if start_date and row_date is None:
            continue
        if end_date and row_date is None:
            continue
        if menu and menu != "Todos" and row.get("menu") != menu:
            continue
        if turno and turno != "Todos" and row.get("turno") != turno:
            continue
        if not include_unregistered and (is_unregistered(row.get("menu")) or is_unregistered(row.get("turno"))):
            continue
        filtered.append(row)
    return filtered


def evidence_state(n: int, insufficient_threshold: int = INSUFFICIENT_THRESHOLD, operative_threshold: int = OPERATIVE_THRESHOLD) -> dict[str, Any]:
    if n < insufficient_threshold:
        return {
            "status": "Evidencia insuficiente",
            "missing": insufficient_threshold - n,
            "level": "low",
        }
    if n < operative_threshold:
        return {
            "status": "Tendencia preliminar",
            "missing": operative_threshold - n,
            "level": "medium",
        }
    return {
        "status": "Evidencia operativa disponible",
        "missing": 0,
        "level": "high",
    }


def compare_current_previous_periods(records: list[dict[str, Any]], days: int = 7) -> PeriodComparison:
    dated = [row for row in records if row.get("fecha") is not None]
    if not dated:
        return PeriodComparison(None, None, None, None, 0, 0, False)
    end = max(row["fecha"] for row in dated)
    current_start = end - timedelta(days=days - 1)
    previous_end = current_start - timedelta(days=1)
    previous_start = previous_end - timedelta(days=days - 1)
    current = [row for row in dated if current_start <= row["fecha"] <= end]
    previous = [row for row in dated if previous_start <= row["fecha"] <= previous_end]
    current_mean = descriptive_stats(current)["mean"]
    previous_mean = descriptive_stats(previous)["mean"]
    if current_mean is None or previous_mean is None:
        return PeriodComparison(current_mean, previous_mean, None, None, len(current), len(previous), previous_mean == 0)
    diff = current_mean - previous_mean
    previous_was_zero = previous_mean == 0
    pct_change = None if previous_was_zero else (diff / previous_mean) * 100
    return PeriodComparison(current_mean, previous_mean, diff, pct_change, len(current), len(previous), previous_was_zero)


def limited_interpretation(
    records: list[dict[str, Any]],
    insufficient_threshold: int = INSUFFICIENT_THRESHOLD,
    operative_threshold: int = OPERATIVE_THRESHOLD,
) -> str:
    n = len(records)
    state = evidence_state(n, insufficient_threshold, operative_threshold)
    dominant, support = predominant_class(records)
    if state["level"] == "low":
        return (
            f"No se emite recomendacion operativa: hay {n} registros validos. "
            f"Faltan {state['missing']} para alcanzar el umbral provisional inicial."
        )
    if state["level"] == "medium":
        return (
            f"Se observa una tendencia preliminar con {n} registros. "
            f"El alimento con mayor participacion visual promedio es {dominant}; conviene seguir registrando datos."
        )
    return (
        f"Los datos sugieren revisar {dominant}. Se recomienda evaluar preparacion, aceptacion o porcion, "
        f"sin asumir causalidad; el resultado se sustenta en {support} registros."
    )
