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
MONTH_LABELS = {
    1: "ene.",
    2: "feb.",
    3: "mar.",
    4: "abr.",
    5: "may.",
    6: "jun.",
    7: "jul.",
    8: "ago.",
    9: "sep.",
    10: "oct.",
    11: "nov.",
    12: "dic.",
}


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


def display_class_name(value: Any) -> str:
    text = normalize_text(value)
    if text == NO_RESIDUE_CLASS:
        return "Sin residuo detectado"
    return text.capitalize() if text else "Sin dato"


def format_day_label(value: date) -> str:
    return f"{value.day:02d} {MONTH_LABELS[value.month]}"


def safe_percent(value: Any) -> float:
    return parse_float(value) or 0.0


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


def sorted_food_averages(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    averages = average_by_food_class(records)
    rows = [
        {
            "clase": name,
            "etiqueta": display_class_name(name),
            "area_visual_pct": averages[name],
            "n": len(records),
        }
        for name in FOOD_CLASSES
    ]
    return sorted(rows, key=lambda row: (-row["area_visual_pct"], row["clase"]))


def relative_food_participation(records: list[dict[str, Any]]) -> dict[str, Any]:
    foods = sorted_food_averages(records)
    total_food = sum(row["area_visual_pct"] for row in foods)
    if total_food <= 0:
        return {
            "kind": "empty",
            "n": len(records),
            "total_food_area_pct": 0.0,
            "items": [],
            "message": "Sin alimento detectado.",
        }
    items = [
        {
            **row,
            "participacion_pct": 100.0 * row["area_visual_pct"] / total_food,
        }
        for row in foods
    ]
    return {
        "kind": "chart",
        "n": len(records),
        "total_food_area_pct": total_food,
        "items": items,
        "message": "",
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
        series.append(
            {
                "fecha": day,
                "fecha_label": format_day_label(day),
                "n": stats["n"],
                "residuo_visual_promedio": stats["mean"],
            }
        )
    return series


def trend_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    series = daily_series(records)
    total_n = sum(int(row["n"]) for row in series)
    if total_n == 0:
        return {"kind": "empty", "n": 0, "days": 0, "series": [], "message": "Aun no hay suficientes registros para mostrar una tendencia."}
    if len(series) == 1:
        point = series[0]
        return {
            "kind": "single",
            "n": total_n,
            "days": 1,
            "series": series,
            "message": (
                "Existe una sola observacion diaria; todavia no puede evaluarse una tendencia. "
                f"{point['fecha_label']}: {point['residuo_visual_promedio']:.2f}%."
            ),
        }
    return {"kind": "chart", "n": total_n, "days": len(series), "series": series, "message": ""}


def predominant_distribution_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = predominant_frequency(records)
    items = [
        {
            "clase": cls,
            "etiqueta": display_class_name(cls),
            "frecuencia": int(count),
        }
        for cls, count in counts.items()
        if int(count) > 0
    ]
    items.sort(key=lambda row: (-row["frecuencia"], row["etiqueta"]))
    n = sum(row["frecuencia"] for row in items)
    if n == 0:
        return {"kind": "empty", "n": 0, "items": [], "message": "Sin datos."}
    if n <= 2:
        top = items[0]
        return {
            "kind": "single",
            "n": n,
            "items": items,
            "message": f"{top['etiqueta']} fue predominante en {top['frecuencia']} de {n} analisis.",
        }
    return {"kind": "chart", "n": n, "items": items, "message": ""}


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
        if not include_unregistered and (
            row.get("legacy") or is_unregistered(row.get("menu")) or is_unregistered(row.get("turno"))
        ):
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


def group_average(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        value = normalize_text(row.get(field))
        if is_unregistered(value):
            continue
        grouped.setdefault(value, []).append(row)

    items = []
    for value, group in grouped.items():
        stats = descriptive_stats(group)
        if stats["n"] == 0:
            continue
        items.append(
            {
                field: value,
                "promedio": stats["mean"],
                "mediana": stats["median"],
                "n": stats["n"],
            }
        )
    items.sort(key=lambda row: (-(row["promedio"] or 0), row[field]))
    if not items:
        return {"kind": "empty", "items": [], "message": f"Todavia no existen registros con {field} para comparar."}
    if len(items) == 1:
        item = items[0]
        return {
            "kind": "single",
            "items": items,
            "message": f"Solo existe un {field} con datos: {item[field]} (n={item['n']}, promedio {item['promedio']:.2f}%).",
        }
    return {"kind": "chart", "items": items, "message": ""}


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


def period_comparison_summary(records: list[dict[str, Any]], days: int = 7) -> dict[str, Any]:
    comparison = compare_current_previous_periods(records, days)
    if comparison.current_n == 0:
        return {"kind": "empty", "comparison": comparison, "message": "El periodo actual no tiene registros."}
    if comparison.previous_n == 0:
        return {
            "kind": "current_only",
            "comparison": comparison,
            "message": "Aun no existe un periodo anterior comparable.",
        }
    if comparison.absolute_difference is None:
        return {"kind": "empty", "comparison": comparison, "message": "Se necesita al menos otro periodo para realizar la comparacion."}
    if abs(comparison.absolute_difference) < 1e-9:
        direction = "se mantuvo"
    elif comparison.absolute_difference > 0:
        direction = "aumento"
    else:
        direction = "disminuyo"
    return {
        "kind": "chart",
        "comparison": comparison,
        "direction": direction,
        "message": f"El residuo visual {direction} {abs(comparison.absolute_difference):.2f} puntos porcentuales.",
    }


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
