import tempfile
import unittest
from pathlib import Path

from app.data.repository import PredictionCsvRepository
from app.data.schema import NO_RESIDUE_CLASS
from app.stats.descriptive import (
    average_by_food_class,
    compare_current_previous_periods,
    count_summary,
    daily_series,
    descriptive_stats,
    evidence_state,
    filter_records,
    prepare_records,
    predominant_class,
    predominant_frequency,
    predominant_from_food_values,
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
):
    return {
        "id": f"id-{idx}",
        "fecha_hora": fecha,
        "menu": menu,
        "turno": turno,
        "fuente_imagen": fuente,
        "imagen_id": "",
        "checkpoint": "best_model.pth",
        "modelo_version": "2.0",
        "fondo_pct": 100 - total,
        "arroz_pct": arroz,
        "papa_pct": papa,
        "pollo_pct": pollo,
        "salsa_pct": salsa,
        "clase_predominante": "salsa",
        "residuo_visual_total_pct": total,
        "calidad_captura": "",
        "observaciones": "",
        "created_at": "2026-07-10T13:00:00Z",
    }


LEGACY_ROW = row(
    "legacy",
    "2026-07-01 12:00:00",
    menu="No registrado",
    turno="No registrado",
    fuente="legacy",
    total=5,
)
LEGACY_ROW["id"] = "legacy-test"


class DashboardStatsTests(unittest.TestCase):
    def records(self):
        rows = [
            row(1, "2026-07-01 12:00:00", total=10, arroz=5, papa=1, pollo=2, salsa=2),
            row(2, "2026-07-02 12:00:00", total=20, arroz=1, papa=8, pollo=7, salsa=4),
            row(3, "2026-07-03 12:00:00", menu="Menu B", turno="Cena", total=0, arroz=0, papa=0, pollo=0, salsa=0),
        ]
        return prepare_records(rows)

    def test_empty_dataset(self):
        self.assertEqual(prepare_records([]), [])
        self.assertEqual(descriptive_stats([])["n"], 0)

    def test_only_legacy_records(self):
        records = prepare_records([LEGACY_ROW])
        summary = count_summary(records)

        self.assertEqual(summary["total"], 1)
        self.assertEqual(summary["legacy"], 1)
        self.assertEqual(summary["contextualized"], 0)

    def test_contextualized_valid_records(self):
        summary = count_summary(self.records())

        self.assertEqual(summary["contextualized"], 3)
        self.assertEqual(summary["operational"], 3)

    def test_mean_and_median(self):
        stats = descriptive_stats(self.records())

        self.assertEqual(stats["mean"], 10)
        self.assertEqual(stats["median"], 10)

    def test_std_with_single_observation(self):
        stats = descriptive_stats(self.records()[:1])

        self.assertEqual(stats["std"], 0)

    def test_quartiles(self):
        stats = descriptive_stats(self.records())

        self.assertEqual(stats["q1"], 5)
        self.assertEqual(stats["q3"], 15)

    def test_predominant_class(self):
        dominant, support = predominant_class(self.records())

        self.assertEqual(dominant, "papa")
        self.assertEqual(support, 3)

    def test_tie_between_classes_is_deterministic(self):
        dominant = predominant_from_food_values({"arroz": 2, "papa": 2, "pollo": 1, "salsa": 0})

        self.assertEqual(dominant, "arroz")

    def test_all_residue_zero(self):
        dominant = predominant_from_food_values({"arroz": 0, "papa": 0, "pollo": 0, "salsa": 0})

        self.assertEqual(dominant, NO_RESIDUE_CLASS)

    def test_daily_grouping(self):
        series = daily_series(self.records())

        self.assertEqual(len(series), 3)
        self.assertEqual(series[0]["n"], 1)

    def test_filter_by_date(self):
        filtered = filter_records(self.records(), start_date=self.records()[1]["fecha"], end_date=self.records()[1]["fecha"])

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-2")

    def test_filter_by_menu(self):
        filtered = filter_records(self.records(), menu="Menu B")

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["menu"], "Menu B")

    def test_filter_by_turno(self):
        filtered = filter_records(self.records(), turno="Cena")

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["turno"], "Cena")

    def test_current_period_without_records(self):
        comparison = compare_current_previous_periods([])

        self.assertEqual(comparison.current_n, 0)
        self.assertIsNone(comparison.current_value)

    def test_previous_period_without_records(self):
        comparison = compare_current_previous_periods(prepare_records([row(1, "2026-07-03 12:00:00")]), days=1)

        self.assertEqual(comparison.previous_n, 0)
        self.assertIsNone(comparison.previous_value)

    def test_previous_period_with_zero_value(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 12:00:00", total=0, arroz=0, papa=0, pollo=0, salsa=0),
                row(2, "2026-07-02 12:00:00", total=20),
            ]
        )
        comparison = compare_current_previous_periods(records, days=1)

        self.assertTrue(comparison.previous_was_zero)
        self.assertIsNone(comparison.percentage_change)

    def test_evidence_insufficient(self):
        state = evidence_state(4)

        self.assertEqual(state["status"], "Evidencia insuficiente")

    def test_evidence_preliminary(self):
        state = evidence_state(12)

        self.assertEqual(state["status"], "Tendencia preliminar")

    def test_evidence_operational(self):
        state = evidence_state(20)

        self.assertEqual(state["status"], "Evidencia operativa disponible")

    def test_missing_or_invalid_values_are_skipped(self):
        invalid = row(2, "2026-07-02 12:00:00")
        invalid["residuo_visual_total_pct"] = "nan"
        records = prepare_records([row(1, "2026-07-01 12:00:00"), invalid])

        self.assertEqual(len(records), 1)

    def test_predominant_frequency_and_average_by_class(self):
        records = self.records()

        self.assertEqual(predominant_frequency(records)["arroz"], 1)
        self.assertIn("papa", average_by_food_class(records))

    def test_legacy_compatibility_through_repository(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "registro.csv"
        path.write_text(
            "fecha_hora,modelo,fondo,arroz,papa,pollo,salsa,total_comida_pct\n"
            "2026-07-10 13:12:23,Modelo,99,0,1,0,0,1\n",
            encoding="utf-8",
        )

        records = prepare_records(PredictionCsvRepository(path).read_records())

        self.assertEqual(count_summary(records)["legacy"], 1)

    def test_dashboard_apptest_renders_with_temp_csv(self):
        import config
        from streamlit.testing.v1 import AppTest

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "registro.csv"
        repo = PredictionCsvRepository(path)
        repo.create_empty()
        repo.append_prediction(
            stats={
                "pct_comida": 8,
                "fondo": {"pct_total": 92},
                "arroz": {"pct_total": 2},
                "papa": {"pct_total": 3},
                "pollo": {"pct_total": 1},
                "salsa": {"pct_total": 2},
            },
            meta={"version": "2.0"},
            checkpoint="best_model.pth",
            menu="Menu AppTest",
            turno="Almuerzo",
            fuente_imagen="unit_test",
        )

        original_path = config.PREDICTIONS_LOG_CSV
        config.PREDICTIONS_LOG_CSV = str(path)
        try:
            at = AppTest.from_file("app/main.py")
            at.run(timeout=40)
        finally:
            config.PREDICTIONS_LOG_CSV = original_path

        self.assertFalse(at.exception)
        self.assertTrue(any("Panel Ejecutivo" in tab.label for tab in at.tabs))


if __name__ == "__main__":
    unittest.main()
