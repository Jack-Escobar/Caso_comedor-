import csv
import math
import tempfile
import unittest
from pathlib import Path

from app.data.migrations import safe_migrate_csv
from app.data.repository import PredictionCsvRepository
from app.data.schema import (
    EXTENDED_COLUMNS,
    CsvSchemaError,
    NO_RESIDUE_CLASS,
    predominant_food_class,
)


LEGACY_CSV = """fecha_hora,modelo,fondo,arroz,papa,pollo,salsa,total_comida_pct
2026-07-10 13:12:23,Smaller U-Net v2,99.93,0.01,0.01,0.02,0.04,0.08
2026-07-10 13:14:24,Smaller U-Net v2,99.94,0.03,0.0,0.01,0.02,0.06
2026-07-10 13:42:02,Smaller U-Net v2,99.47,0.01,0.49,0.02,0.01,0.53
2026-07-10 13:42:31,Smaller U-Net v2,99.98,0.01,0.0,0.0,0.01,0.02
"""


class FailingRepository(PredictionCsvRepository):
    def _replace_file(self, temp_path: Path) -> None:
        raise RuntimeError("fallo simulado")


class CsvRepositoryTests(unittest.TestCase):
    def make_path(self, name="registro.csv"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / name

    def read_header(self, path: Path):
        with path.open("r", newline="", encoding="utf-8") as f:
            return next(csv.reader(f))

    def minimal_record(self):
        return {
            "id": "test-id",
            "fecha_hora": "2026-07-10 13:00:00",
            "menu": "No registrado",
            "turno": "No registrado",
            "fuente_imagen": "unit_test",
            "imagen_id": "",
            "checkpoint": "best_model.pth",
            "modelo_version": "2.0",
            "fondo_pct": 90,
            "arroz_pct": 1,
            "papa_pct": 2,
            "pollo_pct": 3,
            "salsa_pct": 4,
            "clase_predominante": "salsa",
            "residuo_visual_total_pct": 10,
            "calidad_captura": "",
            "observaciones": "",
            "created_at": "2026-07-10T13:00:00Z",
        }

    def test_missing_csv_creates_empty_extended_file(self):
        path = self.make_path()
        repo = PredictionCsvRepository(path)

        self.assertEqual(repo.read_records(), [])
        self.assertEqual(self.read_header(path), EXTENDED_COLUMNS)

    def test_empty_csv_creates_header(self):
        path = self.make_path()
        path.write_text("", encoding="utf-8")

        report = safe_migrate_csv(path)

        self.assertTrue(report.migrated)
        self.assertEqual(report.after_count, 0)
        self.assertEqual(self.read_header(path), EXTENDED_COLUMNS)

    def test_header_only_legacy_csv_migrates_to_header_only_extended(self):
        path = self.make_path()
        path.write_text("fecha_hora,modelo,fondo,arroz,papa,pollo,salsa,total_comida_pct\n", encoding="utf-8")

        report = safe_migrate_csv(path)

        self.assertEqual(report.before_count, 0)
        self.assertEqual(report.after_count, 0)
        self.assertEqual(self.read_header(path), EXTENDED_COLUMNS)

    def test_migrates_legacy_schema(self):
        path = self.make_path()
        path.write_text(LEGACY_CSV, encoding="utf-8")

        report = safe_migrate_csv(path)
        rows = PredictionCsvRepository(path).read_records()

        self.assertTrue(report.migrated)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["menu"], "No registrado")
        self.assertEqual(rows[0]["fuente_imagen"], "legacy")
        self.assertEqual(rows[0]["fondo_pct"], "99.93")
        self.assertEqual(rows[0]["residuo_visual_total_pct"], "0.08")

    def test_preserves_four_existing_records(self):
        path = self.make_path()
        path.write_text(LEGACY_CSV, encoding="utf-8")

        safe_migrate_csv(path)

        self.assertEqual(len(PredictionCsvRepository(path).read_records()), 4)

    def test_migration_is_idempotent_and_preserves_ids(self):
        path = self.make_path()
        path.write_text(LEGACY_CSV, encoding="utf-8")

        safe_migrate_csv(path)
        first_ids = [row["id"] for row in PredictionCsvRepository(path).read_records()]
        second_report = safe_migrate_csv(path)
        second_ids = [row["id"] for row in PredictionCsvRepository(path).read_records()]

        self.assertFalse(second_report.migrated)
        self.assertEqual(first_ids, second_ids)

    def test_predominant_food_class_excludes_background(self):
        row = {"arroz_pct": 1, "papa_pct": 5, "pollo_pct": 3, "salsa_pct": 2}

        self.assertEqual(predominant_food_class(row), "papa")

    def test_predominant_food_class_all_zero(self):
        row = {"arroz_pct": 0, "papa_pct": 0, "pollo_pct": 0, "salsa_pct": 0}

        self.assertEqual(predominant_food_class(row), NO_RESIDUE_CLASS)

    def test_missing_values_are_neutral_in_legacy_migration(self):
        path = self.make_path()
        path.write_text(
            "fecha_hora,modelo,fondo,arroz,papa,pollo,salsa,total_comida_pct\n"
            "2026-07-10 13:00:00,Modelo,99,,,,,0\n",
            encoding="utf-8",
        )

        safe_migrate_csv(path)
        row = PredictionCsvRepository(path).read_records()[0]

        self.assertEqual(row["arroz_pct"], "0")
        self.assertEqual(row["clase_predominante"], NO_RESIDUE_CLASS)

    def test_non_numeric_values_are_rejected(self):
        path = self.make_path()
        record = self.minimal_record()
        record["arroz_pct"] = "abc"

        with self.assertRaises(CsvSchemaError):
            PredictionCsvRepository(path).append_record(record)

    def test_negative_values_are_rejected(self):
        path = self.make_path()
        record = self.minimal_record()
        record["papa_pct"] = -1

        with self.assertRaises(CsvSchemaError):
            PredictionCsvRepository(path).append_record(record)

    def test_nan_and_infinite_values_are_rejected(self):
        path = self.make_path()
        for value in [math.nan, math.inf, -math.inf]:
            record = self.minimal_record()
            record["pollo_pct"] = value
            with self.assertRaises(CsvSchemaError):
                PredictionCsvRepository(path).append_record(record)

    def test_append_prediction_adds_record(self):
        path = self.make_path()
        repo = PredictionCsvRepository(path)
        stats = {
            "pct_comida": 6,
            "fondo": {"pct_total": 94},
            "arroz": {"pct_total": 1},
            "papa": {"pct_total": 2},
            "pollo": {"pct_total": 3},
            "salsa": {"pct_total": 0},
        }

        row = repo.append_prediction(stats=stats, meta={"version": "2.0"}, checkpoint="best_model.pth")

        self.assertEqual(row["residuo_visual_total_pct"], "6")
        self.assertEqual(row["clase_predominante"], "pollo")
        self.assertEqual(len(repo.read_records()), 1)

    def test_column_order_is_stable(self):
        path = self.make_path()
        PredictionCsvRepository(path).create_empty()

        self.assertEqual(self.read_header(path), EXTENDED_COLUMNS)

    def test_failed_write_does_not_replace_original_file(self):
        path = self.make_path()
        path.write_text(LEGACY_CSV, encoding="utf-8")
        safe_migrate_csv(path)
        original = path.read_text(encoding="utf-8")

        with self.assertRaises(RuntimeError):
            FailingRepository(path).append_record(self.minimal_record())

        self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_windows_path_with_pathlib(self):
        path = self.make_path("nested\\registro.csv")
        repo = PredictionCsvRepository(path)

        repo.create_empty()

        self.assertTrue(path.exists())
        self.assertEqual(self.read_header(path), EXTENDED_COLUMNS)


if __name__ == "__main__":
    unittest.main()
