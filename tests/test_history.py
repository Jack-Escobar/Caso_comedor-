import csv
import tempfile
import unittest
from pathlib import Path

from app.data.repository import PredictionCsvRepository
from app.data.schema import EXTENDED_COLUMNS
from app.stats.history import (
    ALL_OPTION,
    CONTEXTUALIZED_TYPE,
    LEGACY_TYPE,
    HistoryFilters,
    detail_rows,
    export_filtered_csv,
    filter_history_records,
    history_kpis,
    prepare_history_records,
    table_rows,
)


def row(
    idx,
    fecha,
    *,
    menu="Menu A",
    turno="Almuerzo",
    fuente="upload",
    total=10,
    arroz=1,
    papa=2,
    pollo=3,
    salsa=4,
    fondo=90,
    checkpoint="best_model.pth",
    calidad="",
    observaciones="",
):
    foods = {"arroz": arroz, "papa": papa, "pollo": pollo, "salsa": salsa}
    predominant = "sin_residuo_detectado" if all(value == 0 for value in foods.values()) else max(foods, key=foods.get)
    return {
        "id": f"id-{idx}",
        "fecha_hora": fecha,
        "menu": menu,
        "turno": turno,
        "fuente_imagen": fuente,
        "imagen_id": "",
        "checkpoint": checkpoint,
        "modelo_version": "2.0",
        "fondo_pct": fondo,
        "arroz_pct": arroz,
        "papa_pct": papa,
        "pollo_pct": pollo,
        "salsa_pct": salsa,
        "clase_predominante": predominant,
        "residuo_visual_total_pct": total,
        "calidad_captura": calidad,
        "observaciones": observaciones,
        "created_at": "2026-07-10T13:00:00Z",
    }


LEGACY = row(
    "legacy",
    "2026-07-01 12:00:00",
    menu="No registrado",
    turno="No registrado",
    fuente="legacy",
    total=5,
    arroz=5,
    papa=0,
    pollo=0,
    salsa=0,
    observaciones="Registro migrado desde esquema anterior",
)
LEGACY["id"] = "legacy-test"


class HistoryTests(unittest.TestCase):
    def make_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / "registro.csv"

    def records(self):
        rows = [
            row(1, "2026-07-01 12:00:00", menu="Menu A", turno="Almuerzo", fuente="upload", total=10, arroz=4),
            row(2, "2026-07-02 12:00:00", menu="Menu B", turno="Cena", fuente="camera_input", total=20, papa=8),
            row(3, "2026-07-03 12:00:00", menu="Menu A", turno="Almuerzo", fuente="opencv_auto", total=30, pollo=9),
            LEGACY,
        ]
        return prepare_history_records(rows)

    def test_empty_history(self):
        self.assertEqual(prepare_history_records([]), [])
        self.assertEqual(history_kpis([])["total"], 0)

    def test_empty_csv_history(self):
        path = self.make_path()
        repo = PredictionCsvRepository(path)
        repo.create_empty()

        self.assertEqual(prepare_history_records(repo.export_records()), [])

    def test_history_with_legacy_records(self):
        records = prepare_history_records([LEGACY])

        self.assertTrue(records[0]["legacy"])
        self.assertEqual(records[0]["menu_display"], "No registrado")
        self.assertEqual(history_kpis(records)["legacy"], 1)

    def test_history_with_contextualized_records(self):
        records = prepare_history_records([row(1, "2026-07-01 12:00:00")])

        self.assertTrue(records[0]["contextualized"])
        self.assertEqual(history_kpis(records)["contextualized"], 1)

    def test_filter_by_date(self):
        records = self.records()
        filtered = filter_history_records(records, HistoryFilters(start_date=records[1]["fecha"], end_date=records[1]["fecha"]))

        self.assertEqual([record["id"] for record in filtered], ["id-2"])

    def test_filter_by_menu(self):
        filtered = filter_history_records(self.records(), HistoryFilters(menu="Menu B"))

        self.assertEqual([record["menu_display"] for record in filtered], ["Menu B"])

    def test_filter_by_turno(self):
        filtered = filter_history_records(self.records(), HistoryFilters(turno="Cena"))

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["turno_display"], "Cena")

    def test_filter_by_predominant_class(self):
        filtered = filter_history_records(self.records(), HistoryFilters(clase_predominante="Papa"))

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-2")

    def test_filter_by_source(self):
        filtered = filter_history_records(self.records(), HistoryFilters(fuente_imagen="opencv_auto"))

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-3")

    def test_filter_by_residue_range(self):
        filtered = filter_history_records(self.records(), HistoryFilters(residue_min=15, residue_max=25))

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-2")

    def test_include_and_exclude_unregistered(self):
        records = self.records()
        excluded = filter_history_records(records, HistoryFilters(include_unregistered=False))
        included = filter_history_records(records, HistoryFilters(include_unregistered=True))

        self.assertEqual(len(excluded), 3)
        self.assertEqual(len(included), 4)

    def test_record_type_contextualized_and_legacy(self):
        records = self.records()
        contextualized = filter_history_records(records, HistoryFilters(record_type=CONTEXTUALIZED_TYPE))
        legacy = filter_history_records(records, HistoryFilters(record_type=LEGACY_TYPE))

        self.assertEqual(len(contextualized), 3)
        self.assertEqual(len(legacy), 1)

    def test_combined_filters(self):
        filtered = filter_history_records(
            self.records(),
            HistoryFilters(menu="Menu A", turno="Almuerzo", residue_min=25, record_type=CONTEXTUALIZED_TYPE),
        )

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-3")

    def test_kpis_for_filtered_subset(self):
        filtered = filter_history_records(self.records(), HistoryFilters(menu="Menu A", include_unregistered=False))
        kpis = history_kpis(filtered)

        self.assertEqual(kpis["total"], 2)
        self.assertEqual(kpis["contextualized"], 2)
        self.assertEqual(kpis["mean"], 20)
        self.assertEqual(kpis["median"], 20)
        self.assertEqual(kpis["min"], 10)
        self.assertEqual(kpis["max"], 30)
        self.assertEqual(kpis["most_frequent_class"], "Arroz")

    def test_table_rows_are_user_friendly(self):
        table = table_rows(self.records())
        values = [value for item in table for value in item.values()]

        self.assertIn("Residuo visual total", table[0])
        self.assertTrue(table[0]["Residuo visual total"].endswith("%"))
        self.assertFalse(any(str(value).lower() in {"nan", "none", "inf", "-inf"} for value in values))

    def test_detail_complete_record(self):
        details = detail_rows(self.records()[0])
        values = {item["Campo"]: item["Valor"] for item in details}

        self.assertEqual(values["Menu"], "Menu A")
        self.assertEqual(values["Residuo visual total"], "10.00%")
        self.assertEqual(values["Arroz"], "4.00%")

    def test_detail_legacy_record(self):
        details = detail_rows(prepare_history_records([LEGACY])[0])
        values = {item["Campo"]: item["Valor"] for item in details}

        self.assertEqual(values["Menu"], "No registrado")
        self.assertEqual(values["Turno"], "No registrado")
        self.assertEqual(values["Fuente"], "legacy")

    def test_export_filtered_subset(self):
        records = filter_history_records(self.records(), HistoryFilters(menu="Menu B"))
        exported = export_filtered_csv(records).decode("utf-8-sig").splitlines()
        rows = list(csv.DictReader(exported))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "id-2")
        self.assertEqual(list(rows[0].keys()), EXTENDED_COLUMNS)

    def test_export_zero_results(self):
        exported = export_filtered_csv([]).decode("utf-8-sig").splitlines()
        rows = list(csv.DictReader(exported))

        self.assertEqual(rows, [])
        self.assertEqual(exported[0].split(","), EXTENDED_COLUMNS)

    def test_query_does_not_modify_csv(self):
        path = self.make_path()
        repo = PredictionCsvRepository(path)
        repo.append_record(row(1, "2026-07-01 12:00:00"))
        before = path.read_text(encoding="utf-8")

        prepare_history_records(repo.export_records())

        self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_filtering_does_not_modify_csv(self):
        path = self.make_path()
        repo = PredictionCsvRepository(path)
        repo.append_record(row(1, "2026-07-01 12:00:00"))
        before = path.read_text(encoding="utf-8")
        records = prepare_history_records(repo.export_records())

        filter_history_records(records, HistoryFilters(menu="Menu A"))

        self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_dashboard_apptest_includes_history_without_exceptions(self):
        import config
        from streamlit.testing.v1 import AppTest

        path = self.make_path()
        repo = PredictionCsvRepository(path)
        repo.append_record(row(1, "2026-07-01 12:00:00"))

        original_path = config.PREDICTIONS_LOG_CSV
        config.PREDICTIONS_LOG_CSV = str(path)
        try:
            at = AppTest.from_file("app/main.py")
            at.run(timeout=50)
        finally:
            config.PREDICTIONS_LOG_CSV = original_path

        self.assertFalse(at.exception)
        self.assertTrue(any("Panel Ejecutivo" in tab.label for tab in at.tabs))
        self.assertTrue(any("Nuevo Analisis" in tab.label for tab in at.tabs))
        self.assertTrue(any("Historial" in tab.label for tab in at.tabs))


if __name__ == "__main__":
    unittest.main()
