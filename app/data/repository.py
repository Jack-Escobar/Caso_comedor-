from __future__ import annotations

import csv
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .migrations import MigrationReport, read_csv_rows, safe_migrate_csv
from .schema import (
    EXTENDED_COLUMNS,
    CsvSchemaError,
    format_percent,
    is_extended_header,
    normalize_text,
    predominant_food_class,
    utc_now_iso,
    validate_extended_row,
)


class PredictionCsvRepository:
    """Repository for prediction records stored as an extended CSV."""

    def __init__(self, path: str | Path, backup_path: str | Path | None = None):
        self.path = Path(path)
        self.backup_path = Path(backup_path) if backup_path else None

    def exists(self) -> bool:
        return self.path.exists()

    def ensure_schema(self) -> MigrationReport:
        return safe_migrate_csv(self.path, self.backup_path)

    def create_empty(self) -> None:
        self._write_rows_atomic([])

    def read_records(self) -> list[dict[str, str]]:
        self.ensure_schema()
        fieldnames, rows = read_csv_rows(self.path)
        if not fieldnames:
            return []
        if not is_extended_header(fieldnames):
            raise CsvSchemaError("El CSV no tiene el esquema extendido esperado.")
        return [validate_extended_row(row) for row in rows]

    def export_records(self) -> list[dict[str, str]]:
        return self.read_records()

    def append_record(self, record: dict[str, Any]) -> dict[str, str]:
        rows = self.read_records()
        normalized = validate_extended_row(record)
        rows.append(normalized)
        self._write_rows_atomic(rows)
        return normalized

    def append_prediction(
        self,
        *,
        stats: dict[str, Any],
        meta: dict[str, Any],
        checkpoint: str = "",
        menu: str = "No registrado",
        turno: str = "No registrado",
        fuente_imagen: str = "opencv_auto",
        imagen_id: str = "",
        calidad_captura: str = "",
        observaciones: str = "",
        fecha_hora: str | None = None,
    ) -> dict[str, str]:
        fecha_hora = fecha_hora or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "id": str(uuid.uuid4()),
            "fecha_hora": fecha_hora,
            "menu": normalize_text(menu, "No registrado"),
            "turno": normalize_text(turno, "No registrado"),
            "fuente_imagen": normalize_text(fuente_imagen, "desconocido"),
            "imagen_id": normalize_text(imagen_id),
            "checkpoint": normalize_text(checkpoint),
            "modelo_version": normalize_text(
                meta.get("version") or meta.get("model_name"),
                "No registrado",
            ),
            "fondo_pct": format_percent(stats.get("fondo", {}).get("pct_total", 0), "fondo_pct"),
            "arroz_pct": format_percent(stats.get("arroz", {}).get("pct_total", 0), "arroz_pct"),
            "papa_pct": format_percent(stats.get("papa", {}).get("pct_total", 0), "papa_pct"),
            "pollo_pct": format_percent(stats.get("pollo", {}).get("pct_total", 0), "pollo_pct"),
            "salsa_pct": format_percent(stats.get("salsa", {}).get("pct_total", 0), "salsa_pct"),
            "residuo_visual_total_pct": format_percent(
                stats.get("pct_comida", 0),
                "residuo_visual_total_pct",
            ),
            "calidad_captura": normalize_text(calidad_captura),
            "observaciones": normalize_text(observaciones),
            "created_at": utc_now_iso(),
        }
        record["clase_predominante"] = predominant_food_class(record)
        return self.append_record(record)

    def _write_rows_atomic(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        normalized = [validate_extended_row(row) for row in rows]
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with temp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EXTENDED_COLUMNS)
            writer.writeheader()
            writer.writerows(normalized)

        fieldnames, temp_rows = read_csv_rows(temp_path)
        if not is_extended_header(fieldnames):
            temp_path.unlink(missing_ok=True)
            raise CsvSchemaError("La escritura temporal no produjo el esquema esperado.")
        for row in temp_rows:
            validate_extended_row(row)

        self._replace_file(temp_path)

    def _replace_file(self, temp_path: Path) -> None:
        temp_path.replace(self.path)
