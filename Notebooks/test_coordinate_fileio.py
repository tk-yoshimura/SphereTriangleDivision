import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coordinate_fileio import load_division_result, validate_division_result


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results_high_precision"


class CoordinateFileIoTest(unittest.TestCase):
    """Tests for loading and validating archived result JSON files."""

    def test_load_restores_swapped_points(self):
        """Loading should restore all permuted point coordinates."""
        n = 3
        payload = {
            "N": n,
            "points": [
                {"i": 0, "j": 1, "xyz": [0.0, 0.3, 0.95]},
                {"i": 1, "j": 1, "xyz": [0.58, 0.58, 0.58]},
                {"i": 0, "j": 3, "xyz": [0.0, 1.0, 0.0]},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "division_result_3.json"
            src.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            loaded_n, positions = load_division_result(src)

        self.assertEqual(loaded_n, n)
        np.testing.assert_allclose(positions[0, 1], np.array([0.0, 0.3, 0.95]))
        np.testing.assert_allclose(positions[1, 0], np.array([0.3, 0.0, 0.95]))
        np.testing.assert_allclose(positions[0, 3], np.array([0.0, 1.0, 0.0]))

    def test_validate_archived_division_results(self):
        for n in (4, 6):
            with self.subTest(n=n):
                path = RESULTS_DIR / f"division_result_{n}.json"
                loaded_n, positions = load_division_result(path)
                report = validate_division_result(path, tol=1e-8)

                self.assertEqual(loaded_n, n)
                self.assertEqual(np.count_nonzero(np.isfinite(positions[:, :, 0])),
                                 (n + 1) * (n + 2) // 2)
                self.assertTrue(report["valid"])
                self.assertTrue(report["counts"]["ok"])
                self.assertTrue(report["sphere_constraint"]["ok"])
                self.assertTrue(report["arc_constraint"]["ok"])

    def test_validate_division_result_detects_constraint_violation(self):
        """Validation should catch non-unit and off-arc coordinates."""
        n = 3
        payload = {
            "N": n,
            "points": [
                {"i": 0, "j": 1, "xyz": [0.2, 0.3, 0.95]},
                {"i": 0, "j": 3, "xyz": [0.0, 1.0, 0.0]},
                {"i": 1, "j": 1, "xyz": [0.58, 0.58, 0.58]},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bad_division_result_3.json"
            src.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            report = validate_division_result(src, tol=1e-8)

        self.assertFalse(report["valid"])
        self.assertFalse(report["sphere_constraint"]["ok"])
        self.assertFalse(report["arc_constraint"]["ok"])


if __name__ == "__main__":
    unittest.main()
