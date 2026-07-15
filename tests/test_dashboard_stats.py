import tempfile
import unittest
from pathlib import Path

from app.data.repository import PredictionCsvRepository
from app.data.schema import NO_RESIDUE_CLASS
from app.views.dashboard import (
    INCLUDE_UNREGISTERED_DEFAULT,
    _build_bar_figure,
    _build_trend_figure,
    _food_average_dataframe,
    _food_color_map,
    _period_comparison_dataframe,
)
from app.stats.descriptive import (
    average_by_food_class,
    compare_current_previous_periods,
    count_summary,
    daily_series,
    descriptive_stats,
    display_class_name,
    evidence_state,
    filter_records,
    format_day_label,
    group_average,
    period_comparison_summary,
    prepare_records,
    predominant_class,
    predominant_distribution_summary,
    predominant_frequency,
    predominant_from_food_values,
    relative_food_participation,
    sorted_food_averages,
    trend_summary,
)

try:
    import plotly.express as px
except ModuleNotFoundError:
    px = None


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

    def test_daily_grouping_aggregates_same_day_and_formats_label(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 08:00:00", total=10),
                row(2, "2026-07-01 13:00:00", total=20),
            ]
        )
        series = daily_series(records)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0]["n"], 2)
        self.assertEqual(series[0]["residuo_visual_promedio"], 15)
        self.assertEqual(series[0]["fecha_label"], "01 jul.")
        self.assertNotIn(":", series[0]["fecha_label"])

    def test_daily_series_returns_ordered_categorical_dates(self):
        records = prepare_records(
            [
                row(2, "2026-07-11 18:00:00", total=20),
                row(1, "2026-07-10 00:00:00", total=10),
            ]
        )
        series = daily_series(records)

        self.assertEqual([item["fecha_label"] for item in series], ["10 jul.", "11 jul."])
        self.assertTrue(all(":" not in item["fecha_label"] for item in series))

    @unittest.skipIf(px is None, "Plotly not installed")
    def test_trend_figure_uses_categorical_axis_without_hours(self):
        data = __import__("pandas").DataFrame(daily_series(self.records()))
        fig = _build_trend_figure(data)

        self.assertEqual(fig.layout.xaxis.type, "category")
        self.assertEqual(tuple(fig.layout.xaxis.categoryarray), ("01 jul.", "02 jul.", "03 jul."))
        self.assertTrue(all(":" not in str(value) for value in fig.data[0].x))

    def test_format_day_label_uses_date_only(self):
        self.assertEqual(format_day_label(self.records()[0]["fecha"]), "01 jul.")

    def test_trend_summary_empty_single_and_chart(self):
        self.assertEqual(trend_summary([])["kind"], "empty")
        self.assertEqual(trend_summary(self.records()[:1])["kind"], "single")
        self.assertEqual(trend_summary(self.records())["kind"], "chart")

    def test_trend_summary_does_not_split_same_day_observations(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 08:00:00", total=10),
                row(2, "2026-07-01 13:00:00", total=20),
            ]
        )
        summary = trend_summary(records)

        self.assertEqual(summary["kind"], "single")
        self.assertEqual(summary["days"], 1)
        self.assertEqual(summary["n"], 2)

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

    def test_period_summary_requires_previous_period(self):
        summary = period_comparison_summary(prepare_records([row(1, "2026-07-03 12:00:00")]), days=1)

        self.assertEqual(summary["kind"], "current_only")
        self.assertIn("periodo anterior", summary["message"])
        self.assertIsNone(_period_comparison_dataframe(summary))

    def test_period_summary_chart_with_both_periods(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 12:00:00", total=10),
                row(2, "2026-07-02 12:00:00", total=20),
            ]
        )
        summary = period_comparison_summary(records, days=1)

        self.assertEqual(summary["kind"], "chart")
        self.assertEqual(summary["direction"], "aumento")
        self.assertEqual(summary["comparison"].absolute_difference, 10)
        self.assertEqual(len(_period_comparison_dataframe(summary)), 2)

    def test_period_summary_handles_previous_zero_without_relative_change(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 12:00:00", total=0, arroz=0, papa=0, pollo=0, salsa=0),
                row(2, "2026-07-02 12:00:00", total=20),
            ]
        )
        summary = period_comparison_summary(records, days=1)

        self.assertEqual(summary["kind"], "chart")
        self.assertTrue(summary["comparison"].previous_was_zero)
        self.assertIsNone(summary["comparison"].percentage_change)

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

    def test_predominant_distribution_empty_single_and_chart(self):
        self.assertEqual(predominant_distribution_summary([])["kind"], "empty")
        self.assertEqual(predominant_distribution_summary(self.records()[:1])["kind"], "single")
        self.assertEqual(predominant_distribution_summary(self.records())["kind"], "chart")

    def test_predominant_distribution_uses_display_labels(self):
        records = prepare_records([row(1, "2026-07-01 12:00:00", total=0, arroz=0, papa=0, pollo=0, salsa=0)])
        summary = predominant_distribution_summary(records)

        self.assertEqual(summary["items"][0]["etiqueta"], "Sin residuo detectado")
        self.assertNotIn("_", summary["items"][0]["etiqueta"])

    def test_display_class_name_hides_internal_no_residue_code(self):
        self.assertEqual(display_class_name(NO_RESIDUE_CLASS), "Sin residuo detectado")

    def test_sorted_food_averages_descending_without_background(self):
        rows = sorted_food_averages(self.records())

        self.assertEqual([item["clase"] for item in rows], ["papa", "pollo", "arroz", "salsa"])
        self.assertNotIn("fondo", [item["clase"] for item in rows])

    @unittest.skipIf(px is None, "Plotly not installed")
    def test_food_average_chart_uses_distinct_configured_colors(self):
        data = _food_average_dataframe(self.records())
        fig = _build_bar_figure(
            data,
            x="etiqueta",
            y="area_visual_pct",
            y_label="% del area visual de la imagen evaluada",
            color="color_key",
            color_map=_food_color_map(),
        )
        colors_by_class = {trace.name: trace.marker.color for trace in fig.data}

        self.assertEqual(colors_by_class["arroz"], _food_color_map()["arroz"])
        self.assertEqual(colors_by_class["papa"], _food_color_map()["papa"])
        self.assertEqual(colors_by_class["pollo"], _food_color_map()["pollo"])
        self.assertEqual(colors_by_class["salsa"], _food_color_map()["salsa"])
        self.assertEqual(len(set(colors_by_class.values())), 4)

    def test_relative_food_participation_sums_to_one_hundred(self):
        summary = relative_food_participation(self.records())
        total = sum(item["participacion_pct"] for item in summary["items"])

        self.assertEqual(summary["kind"], "chart")
        self.assertAlmostEqual(total, 100.0, places=6)

    def test_relative_food_participation_handles_zero_food(self):
        records = prepare_records([row(1, "2026-07-01 12:00:00", total=0, arroz=0, papa=0, pollo=0, salsa=0)])
        summary = relative_food_participation(records)

        self.assertEqual(summary["kind"], "empty")
        self.assertEqual(summary["items"], [])

    def test_group_average_excludes_unregistered_menu(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 12:00:00", menu="No registrado", total=50),
                row(2, "2026-07-02 12:00:00", menu="Menu A", total=20),
            ]
        )
        summary = group_average(records, "menu")

        self.assertEqual(summary["kind"], "single")
        self.assertEqual(summary["items"][0]["menu"], "Menu A")

    def test_group_average_menu_and_turno_sort_descending(self):
        records = prepare_records(
            [
                row(1, "2026-07-01 12:00:00", menu="Menu Bajo", turno="Almuerzo", total=10),
                row(2, "2026-07-02 12:00:00", menu="Menu Alto", turno="Cena", total=30),
                row(3, "2026-07-03 12:00:00", menu="Menu Alto", turno="Cena", total=50),
            ]
        )
        menu_summary = group_average(records, "menu")
        turno_summary = group_average(records, "turno")

        self.assertEqual(menu_summary["kind"], "chart")
        self.assertEqual(menu_summary["items"][0]["menu"], "Menu Alto")
        self.assertEqual(turno_summary["items"][0]["turno"], "Cena")

    def test_group_average_empty_when_only_unregistered(self):
        records = prepare_records([LEGACY_ROW])
        summary = group_average(records, "menu")

        self.assertEqual(summary["kind"], "empty")
        self.assertEqual(summary["items"], [])

    def test_group_average_reports_median_and_sample_size(self):
        summary = group_average(self.records(), "menu")
        item = next(item for item in summary["items"] if item["menu"] == "Menu A")

        self.assertEqual(item["n"], 2)
        self.assertEqual(item["mediana"], 15)

    def test_include_unregistered_is_disabled_by_default(self):
        self.assertFalse(INCLUDE_UNREGISTERED_DEFAULT)

    def test_operational_filter_excludes_legacy_by_default(self):
        legacy_with_context = row(
            "legacy-context",
            "2026-07-01 12:00:00",
            menu="Menu A",
            turno="Almuerzo",
            fuente="legacy",
            total=50,
        )
        records = prepare_records([legacy_with_context, row(1, "2026-07-02 12:00:00", total=20)])
        filtered = filter_records(records, include_unregistered=False)

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "id-1")

    def test_manual_include_unregistered_keeps_legacy(self):
        records = prepare_records([LEGACY_ROW, row(1, "2026-07-02 12:00:00", total=20)])
        filtered = filter_records(records, include_unregistered=True)

        self.assertEqual(count_summary(filtered)["legacy"], 1)
        self.assertEqual(len(filtered), 2)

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
        self.assertTrue(any(cb.label == "Incluir No registrado" and cb.value is False for cb in at.checkbox))


if __name__ == "__main__":
    unittest.main()
