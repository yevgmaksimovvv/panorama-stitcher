"""Summarize measured errors on the paired Stowe masks (Python standard library)."""
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def summarize(path):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            key = row["region"], int(row["side"]), int(row["x"]), int(row["y"])
            values = float(row["mae_median"]), float(row["mae_ns"])
            if key in data or int(row["pixels"]) != key[1] ** 2 or not all(
                    isfinite(v) and 0 <= v <= 255 for v in values):
                raise ValueError(f"{path}:{i} invalid measurement")
            data[key] = values
    centers = {"floor": (399, 421, 443), "shelves": (220, 242, 264)}
    expected = {(area, n, x, y) for area, heights in centers.items()
                for n in (9, 17) for x in (680, 710, 750, 780, 825) for y in heights}
    if set(data) != expected:
        raise ValueError("Check positions and number of masks")
    for area in centers:
        for n in (9, 17):
            pairs = [v for k, v in data.items() if k[:2] == (area, n)]
            yield (area, n, len(pairs), *(f"{median(a):.2f}" for a in zip(*pairs)),
                   sum(b < a for a, b in pairs))


if __name__ == "__main__":
    path = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] /
            "results" / "report-evidence" / "matched-masks.csv")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("region", "side", "samples", "median_baseline", "median_ns", "wins_ns"))
    out.writerows(summarize(path))
