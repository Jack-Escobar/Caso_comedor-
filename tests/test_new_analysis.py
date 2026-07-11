import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.data.repository import PredictionCsvRepository
from app.data.schema import NO_RESIDUE_CLASS
from app.views.new_analysis import (
    AnalysisContext,
    AnalysisValidationError,
    SOURCE_CAMERA_INPUT,
    SOURCE_OPENCV_AUTO,
    SOURCE_OPENCV_MANUAL,
    SOURCE_UPLOAD,
    STATE_PREFIX,
    build_context,
    get_registered_menu_options,
    predominant_food_from_stats,
    reset_analysis_state,
    resolve_menu,
    resolve_turno,
    run_inference_safely,
    save_result_once,
    store_result,
    update_source_state,
    validate_observaciones,
)


LEGACY_CSV = """fecha_hora,modelo,fondo,arroz,papa,pollo,salsa,total_comida_pct
2026-07-10 13:12:23,Smaller U-Net v2,99.93,0.01,0.01,0.02,0.04,0.08
"""


class NewAnalysisTests(unittest.TestCase):
    def make_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / "registro.csv"

    def meta(self):
        return {
            "version": "2.0",
            "model_name": "Smaller U-Net v2",
            "num_classes": 5,
            "class_names": ["fondo", "arroz", "papa", "pollo", "salsa"],
            "food_classes": ["arroz", "papa", "pollo", "salsa"],
            "colors": [[30, 30, 30], [240, 240, 240], [230, 190, 80], [180, 110, 60], [220, 60, 50]],
        }

    def stats(self, *, no_residue=False):
        if no_residue:
            return {
                "pct_comida": 0,
                "fondo": {"pixels": 65536, "pct_total": 100},
                "arroz": {"pixels": 0, "pct_total": 0},
                "papa": {"pixels": 0, "pct_total": 0},
                "pollo": {"pixels": 0, "pct_total": 0},
                "salsa": {"pixels": 0, "pct_total": 0},
            }
        return {
            "pct_comida": 10,
            "fondo": {"pixels": 58982, "pct_total": 90},
            "arroz": {"pixels": 655, "pct_total": 1},
            "papa": {"pixels": 1311, "pct_total": 2},
            "pollo": {"pixels": 1966, "pct_total": 3},
            "salsa": {"pixels": 2622, "pct_total": 4},
        }

    def image(self):
        return Image.new("RGB", (8, 8), color=(120, 80, 40))

    def put_result(self, state, *, stats=None, source=SOURCE_UPLOAD):
        mask = np.zeros((8, 8), dtype=np.uint8)
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        return store_result(
            state,
            pil_image=self.image(),
            pred_mask=mask,
            mask_rgb=rgb,
            overlay=rgb,
            stats=stats or self.stats(),
            source=source,
            checkpoint="best_model.pth",
        )

    def test_valid_menu_is_accepted(self):
        self.assertEqual(resolve_menu("Menu piloto", ""), "Menu piloto")

    def test_empty_menu_is_rejected(self):
        with self.assertRaises(AnalysisValidationError):
            resolve_menu("", "")

    def test_other_menu_requires_text(self):
        with self.assertRaises(AnalysisValidationError):
            resolve_menu("Otro", "   ")

    def test_menu_name_is_normalized(self):
        self.assertEqual(resolve_menu("Otro", "  arroz   con   pollo  "), "arroz con pollo")

    def test_valid_turno_is_accepted(self):
        self.assertEqual(resolve_turno("Almuerzo", "", ["Desayuno", "Almuerzo", "Cena", "Otro"]), "Almuerzo")

    def test_invalid_turno_is_rejected(self):
        with self.assertRaises(AnalysisValidationError):
            resolve_turno("Madrugada", "", ["Desayuno", "Almuerzo", "Cena", "Otro"])

    def test_empty_observation_is_allowed(self):
        self.assertEqual(validate_observaciones(""), "")

    def test_save_uses_repository_with_context(self):
        repo = PredictionCsvRepository(self.make_path())
        state = {}
        self.put_result(state)
        context = AnalysisContext(menu="Menu A", turno="Almuerzo", observaciones="Prueba")

        record_id, created = save_result_once(repo, state, context, self.meta())
        row = repo.read_records()[0]

        self.assertTrue(created)
        self.assertEqual(record_id, row["id"])
        self.assertEqual(row["menu"], "Menu A")
        self.assertEqual(row["turno"], "Almuerzo")
        self.assertEqual(row["observaciones"], "Prueba")
        self.assertEqual(row["fuente_imagen"], SOURCE_UPLOAD)

    def test_no_residue_prediction_can_be_saved(self):
        repo = PredictionCsvRepository(self.make_path())
        state = {}
        self.put_result(state, stats=self.stats(no_residue=True))
        context = AnalysisContext(menu="Menu B", turno="Cena", observaciones="")

        save_result_once(repo, state, context, self.meta())
        row = repo.read_records()[0]

        self.assertEqual(predominant_food_from_stats(self.stats(no_residue=True)), NO_RESIDUE_CLASS)
        self.assertEqual(row["clase_predominante"], NO_RESIDUE_CLASS)
        self.assertEqual(row["residuo_visual_total_pct"], "0")

    def test_duplicate_save_is_prevented(self):
        repo = PredictionCsvRepository(self.make_path())
        state = {}
        self.put_result(state)
        context = AnalysisContext(menu="Menu A", turno="Almuerzo", observaciones="")

        first_id, first_created = save_result_once(repo, state, context, self.meta())
        second_id, second_created = save_result_once(repo, state, context, self.meta())

        self.assertTrue(first_created)
        self.assertFalse(second_created)
        self.assertEqual(first_id, second_id)
        self.assertEqual(len(repo.read_records()), 1)

    def test_reset_state_removes_only_new_analysis_keys(self):
        state = {f"{STATE_PREFIX}result": "x", f"{STATE_PREFIX}source": SOURCE_UPLOAD, "other": "keep"}

        reset_analysis_state(state)

        self.assertEqual(state, {"other": "keep"})

    def test_legacy_records_remain_compatible_for_menu_catalog(self):
        path = self.make_path()
        path.write_text(LEGACY_CSV, encoding="utf-8")
        repo = PredictionCsvRepository(path)

        self.assertEqual(len(repo.read_records()), 1)
        self.assertEqual(get_registered_menu_options(repo), ["Otro"])

    def test_checkpoint_and_model_version_are_propagated(self):
        repo = PredictionCsvRepository(self.make_path())
        state = {}
        self.put_result(state, source=SOURCE_CAMERA_INPUT)
        context = AnalysisContext(menu="Menu C", turno="Desayuno", observaciones="")

        save_result_once(repo, state, context, self.meta())
        row = repo.read_records()[0]

        self.assertEqual(row["checkpoint"], "best_model.pth")
        self.assertEqual(row["modelo_version"], "2.0")
        self.assertEqual(row["fuente_imagen"], SOURCE_CAMERA_INPUT)

    def test_three_image_sources_are_tracked_in_state(self):
        state = {}
        for source in (SOURCE_UPLOAD, SOURCE_CAMERA_INPUT, SOURCE_OPENCV_MANUAL):
            state[f"{STATE_PREFIX}result"] = {"source": "old"}
            update_source_state(state, source)
            self.assertEqual(state[f"{STATE_PREFIX}source"], source)
            self.assertNotIn(f"{STATE_PREFIX}result", state)

        update_source_state(state, SOURCE_OPENCV_AUTO)
        self.assertEqual(state[f"{STATE_PREFIX}source"], SOURCE_OPENCV_AUTO)

    def test_inference_error_is_returned_as_controlled_message(self):
        def failing_loader(_checkpoint, _num_classes):
            raise RuntimeError("modelo no disponible")

        output, error = run_inference_safely(
            self.image(),
            "best_model.pth",
            self.meta(),
            load_model_fn=failing_loader,
        )

        self.assertIsNone(output)
        self.assertIn("No se pudo ejecutar la inferencia", error)

    def test_build_context_combines_validated_fields(self):
        context = build_context("Otro", " Menu   control ", "Otro", " Turno especial ", "")

        self.assertEqual(context.menu, "Menu control")
        self.assertEqual(context.turno, "Turno especial")
        self.assertEqual(context.observaciones, "")


if __name__ == "__main__":
    unittest.main()
