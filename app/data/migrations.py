from __future__ import annotations

import csv
import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import (
    EXTENDED_COLUMNS,
    LEGACY_COLUMNS,
    LEGACY_DEFAULTS,
    CsvSchemaError,
    ValidationIssue,
    format_percent,
    has_extended_columns,
    is_extended_header,
    is_legacy_header,
    normalize_extended_row,
    predominant_food_class,
    validate_extended_row,
)


@dataclass
class MigrationReport:
    before_count: int = 0
    after_count: int = 0
    old_columns: list[str] = field(default_factory=list)
    new_columns: list[str] = field(default_factory=lambda: EXTENDED_COLUMNS.copy())
    backup_path: Path | None = None
    migrated: bool = False
    rejected_rows: list[ValidationIssue] = field(default_factory=list)
    corrected_rows: list[ValidationIssue] = field(default_factory=list)


def stable_legacy_id(row: dict[str, Any], row_number: int) -> str:
    payload = "|".join(str(row.get(column, "")).strip() for column in LEGACY_COLUMNS)
    digest = hashlib.sha256(f"{row_number}|{payload}".encode("utf-8")).hexdigest()
    return f"legacy-{digest[:16]}"


def legacy_row_to_extended(row: dict[str, Any], row_number: int) -> dict[str, str]:
    extended = {
        "id": stable_legacy_id(row, row_number),
        "fecha_hora": str(row.get("fecha_hora", "")).strip(),
        "menu": LEGACY_DEFAULTS["menu"],
        "turno": LEGACY_DEFAULTS["turno"],
        "fuente_imagen": LEGACY_DEFAULTS["fuente_imagen"],
        "imagen_id": LEGACY_DEFAULTS["imagen_id"],
        "checkpoint": LEGACY_DEFAULTS["checkpoint"],
        "modelo_version": str(row.get("modelo", "")).strip(),
        "fondo_pct": format_percent(row.get("fondo"), "fondo_pct"),
        "arroz_pct": format_percent(row.get("arroz"), "arroz_pct"),
        "papa_pct": format_percent(row.get("papa"), "papa_pct"),
        "pollo_pct": format_percent(row.get("pollo"), "pollo_pct"),
        "salsa_pct": format_percent(row.get("salsa"), "salsa_pct"),
        "residuo_visual_total_pct": format_percent(
            row.get("total_comida_pct"),
            "residuo_visual_total_pct",
        ),
        "calidad_captura": LEGACY_DEFAULTS["calidad_captura"],
        "observaciones": LEGACY_DEFAULTS["observaciones"],
        "created_at": LEGACY_DEFAULTS["created_at"],
    }
    extended["clase_predominante"] = predominant_food_class(extended)
    return validate_extended_row(extended)


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], []

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_extended_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = [validate_extended_row(row) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXTENDED_COLUMNS)
        writer.writeheader()
        writer.writerows(normalized)


def validate_backup(path: Path) -> None:
    if not path.exists():
        raise CsvSchemaError(f"No se pudo crear respaldo: {path}")
    read_csv_rows(path)


def migrate_rows(
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[ValidationIssue], list[ValidationIssue]]:
    rejected: list[ValidationIssue] = []
    corrected: list[ValidationIssue] = []

    if not fieldnames:
        return [], rejected, corrected

    if is_extended_header(fieldnames) or has_extended_columns(fieldnames):
        migrated_rows = []
        for index, row in enumerate(rows, start=2):
            try:
                migrated_rows.append(validate_extended_row(row))
            except CsvSchemaError as exc:
                rejected.append(ValidationIssue(index, str(exc)))
        return migrated_rows, rejected, corrected

    if not is_legacy_header(fieldnames):
        raise CsvSchemaError("El CSV no coincide con el esquema antiguo ni con el extendido.")

    migrated_rows = []
    for index, row in enumerate(rows, start=2):
        try:
            migrated_rows.append(legacy_row_to_extended(row, index))
            corrected.append(ValidationIssue(index, "Registro migrado desde esquema anterior."))
        except CsvSchemaError as exc:
            rejected.append(ValidationIssue(index, str(exc)))

    return migrated_rows, rejected, corrected


def safe_migrate_csv(path: Path, backup_path: Path | None = None) -> MigrationReport:
    path = Path(path)
    backup_path = backup_path or path.with_suffix(path.suffix + ".fase1.bak")
    fieldnames, rows = read_csv_rows(path)
    report = MigrationReport(
        before_count=len(rows),
        old_columns=fieldnames,
        backup_path=backup_path,
    )

    if not path.exists() or path.stat().st_size == 0:
        write_extended_csv(path, [])
        report.after_count = 0
        report.migrated = True
        return report

    if is_extended_header(fieldnames):
        report.after_count = len(rows)
        return report

    if not backup_path.exists():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)
    validate_backup(backup_path)

    migrated_rows, rejected, corrected = migrate_rows(fieldnames, rows)
    report.rejected_rows = rejected
    report.corrected_rows = corrected

    temp_path = path.with_suffix(path.suffix + ".tmp")
    write_extended_csv(temp_path, migrated_rows)
    temp_columns, temp_rows = read_csv_rows(temp_path)
    if not is_extended_header(temp_columns):
        temp_path.unlink(missing_ok=True)
        raise CsvSchemaError("La migracion no produjo el esquema extendido esperado.")
    for row in temp_rows:
        validate_extended_row(row)

    temp_path.replace(path)
    report.after_count = len(migrated_rows)
    report.migrated = True
    return report
