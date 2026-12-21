"""Regression cases for the supplementary practical investigations."""
import csv
import json
from pathlib import Path
import unittest

EVIDENCE = Path(__file__).resolve().parents[2] / "results" / "report-evidence"


class JournalChecks(unittest.TestCase):
    def test_quality_fixture(self):
        with (EVIDENCE/"quality.csv").open(newline="", encoding="utf-8") as stream:
            rows = {r["scene"]: r for r in csv.DictReader(stream)}
        self.assertEqual(len(rows), 9)
        for key in ("flat", "faint", "clipped"):
            self.assertEqual(rows[key]["focus_valid_median"], "")
        self.assertEqual(rows["blur3"]["points"], "105")
        self.assertEqual(rows["blur3"]["hits"], "0")
        self.assertGreater(float(rows["blur3"]["median_distance"]), 3)
        self.assertLess(float(rows["blur2"]["median_distance"]), 3)

    def test_paired_differences(self):
        with (EVIDENCE/"journal-checks.json").open(encoding="utf-8") as f:
            paired = json.load(f)["paired"]
        for region, count in (("floor", 6), ("shelves", 14)):
            pairs = paired[region]["examples"]
            self.assertEqual(len({(r[0],r[1]) for r in pairs}), 15)
            self.assertEqual(sum(r[3]>r[2] for r in pairs), count)
            d = sorted(r[3]-r[2] for r in pairs)
            self.assertAlmostEqual(d[7], paired[region]["median"])

    def test_stored_consistency(self):
        report = json.loads((EVIDENCE/"journal-checks.json").read_text(encoding="utf-8"))
        self.assertEqual(report["graph"]["by_k"]["2"]["disconnected"], [[1,3]])
        for key in ("wall", "only"):
            d = report[key]
            self.assertAlmostEqual(sum(v[2] for v in d["sources"].values()), 100)
            self.assertAlmostEqual(sum(d["latitude_areas"]), 100-d["sources"]["0"][2])
            self.assertEqual(sum(v[0] for v in d["pairs"].values()), d["overall"][0])
            self.assertLessEqual(d["local"]["usable"],d["overall"][0])
        self.assertEqual([k for k,v in report["negative"].items() if v["accepted"]],["control"])


if __name__ == "__main__":
    unittest.main()
