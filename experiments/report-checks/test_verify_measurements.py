"""Run directly or with unittest discovery. PANORAMA_DATA overrides the input folder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import verify_measurements as vm

DATA = Path(os.environ.get("PANORAMA_DATA", vm.DEFAULT_DATA))


class MeasurementChecks(unittest.TestCase):
    def test_summary(self):
        results = vm.verify(DATA)
        controls = results["coverage"]["controls"]
        lost = results["coverage"]["with_losses"]
        self.assertEqual((controls["cases"], controls["full"]), (5, 3))
        self.assertEqual((lost["cases"], lost["full"], lost["partial"],
                          lost["no_raster"], lost["review_only"]), (57, 2, 47, 8, 11))
        self.assertIsNone(results["stowe_by_missing"][8]["measured_min_median_max_pct"])
        self.assertEqual(results["stowe_by_missing"][2]["measured_min_median_max_pct"],
                         [83.89, 94.33, 98.27])
        self.assertEqual(results["fixed_pose_visibility_only"]["subsets"], 557)
        self.assertEqual(results["camera_seams_4k"]["road"]["decrease_pct"], 36.55)
        self.assertEqual(results["mask_metrics"]["window"]["methods"]["hermite"],
                         {"F1": 0.9417, "MAE": 8.378})

    def test_cli(self):
        cmd = [sys.executable, "-B", vm.__file__, "--data"]
        result = subprocess.run(cmd + [str(DATA)], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["coverage"]["all"]["cases"], 62)
        result = subprocess.run(cmd + [str(DATA / "missing")], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_inconsistent_rows(self):
        read = vm.read_csv
        for filename, field, value in [
            ("sphere-62.csv", "measured_solid_angle_pct", "NaN"),
            ("sphere-62.csv", "remaining", "7"),
            ("sphere-62.csv", "strict_sha256", "invalid"),
            ("sphere-62.csv", "preview_pixels", "0"),
            ("observed-limits.csv", "median_pct", "98"),
            ("geometric-limits.csv", "n", "2"),
            ("geometric-limits.csv", "best_omitted", "09"),
            ("seams-4k.csv", "outside", "1"),
            ("seams-4k.csv", "camera_before", "0"),
            ("derivatives.csv", "F1", "0.1"),
            ("derivatives.csv", "mae", "inf"),
            ("derivatives.csv", "unfilled_inside", "1"),
        ]:
            def change(path, columns):
                rows = read(path, columns)
                if path.name == filename:
                    rows[0][field] = value
                return rows
            with self.subTest(filename=filename, field=field), patch.object(vm, "read_csv", change):
                with self.assertRaisesRegex(ValueError, filename):
                    vm.verify(DATA)

    def test_altered_manifest(self):
        rows = vm.read_csv(DATA / "sphere-62.csv", "case")
        manifest = json.loads((DATA / "inputs-62.json").read_text(encoding="utf-8-sig"))
        inputs = manifest["runs"]["stowe-wall"]["inputs"]
        inputs[next(iter(inputs))] = "0"*64
        with self.assertRaisesRegex(ValueError, "JPEG differs"):
            vm.check_manifest(rows, manifest)
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            json.loads('{"runs": {}, "runs": {}}', object_pairs_hook=vm.unique_object)

    def test_swapped_inputs(self):
        rows = vm.read_csv(DATA / "sphere-62.csv", "case")
        manifest = json.loads((DATA / "inputs-62.json").read_text(encoding="utf-8-sig"))
        runs = manifest["runs"]
        runs["stowe-5"], runs["stowe-wall"] = runs["stowe-wall"], runs["stowe-5"]
        with self.assertRaisesRegex(ValueError, "omitted files"):
            vm.check_manifest(rows, manifest)

    def test_missing_data_is_not_zero(self):
        rows = vm.read_csv(DATA / "sphere-62.csv", "case")
        row = next(r for r in rows if not r[vm.COVERAGE])
        row[vm.COVERAGE] = "0"
        with self.assertRaisesRegex(ValueError, "without raster"):
            vm.check_run(row)

    def test_recomputed_instead_of_fixed(self):
        rows = vm.read_csv(DATA / "seams-4k.csv", "case")
        rows[0].update(camera_before="10", camera_after="11")
        self.assertEqual(vm.seams(rows)[rows[0]["case"]]["decrease_pct"], -10.0)


if __name__ == "__main__":
    unittest.main()
