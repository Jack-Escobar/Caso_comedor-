import unittest

import torch

from evaluate import compute_visual_residue_pct, get_food_class_indices


class ResidueDefinitionTests(unittest.TestCase):
    def test_v2_food_indices_include_all_food_classes(self):
        class_names = ["fondo", "arroz", "papa", "pollo", "salsa"]
        food_classes = ["arroz", "papa", "pollo", "salsa"]

        self.assertEqual(
            get_food_class_indices(class_names, food_classes),
            [1, 2, 3, 4],
        )

    def test_visual_residue_pct_sums_multiple_food_classes(self):
        mask = torch.tensor([
            [0, 1, 2],
            [3, 4, 0],
        ])

        self.assertAlmostEqual(
            compute_visual_residue_pct(mask, [1, 2, 3, 4]),
            4 / 6 * 100,
        )

    def test_visual_residue_pct_uses_full_mask_as_denominator(self):
        mask = torch.tensor([
            [0, 0],
            [0, 1],
        ])

        self.assertAlmostEqual(
            compute_visual_residue_pct(mask, [1]),
            25.0,
        )

    def test_empty_mask_returns_zero(self):
        mask = torch.empty((0, 0), dtype=torch.long)

        self.assertEqual(compute_visual_residue_pct(mask, [1]), 0.0)

    def test_missing_food_classes_raises(self):
        with self.assertRaises(ValueError):
            get_food_class_indices(["fondo"], ["arroz"])


if __name__ == "__main__":
    unittest.main()
