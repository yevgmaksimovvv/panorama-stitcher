"""Validate the Harris fixture and report medians, without hard-coded timing targets."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def summarize(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            key = row["scene"], int(row["width"]), int(row["run"])
            if key in rows or int(row["height"]) * 2 != key[1]:
                raise ValueError(f"{path}:{i} duplicate run or incorrect height")
            grid = key[0] == "grid"
            for field in ("points", "correct_unique"):
                if int(row[field]) != (105 if grid else 0):
                    raise ValueError(f"{path}:{i} unexpected {field}")
            err = row["mean_error_px"]
            if (grid and not math.isclose(float(err), math.sqrt(.5), abs_tol=1e-6)) or (not grid and err):
                raise ValueError(f"{path}:{i} invalid localization error")
            elapsed = float(row["elapsed_ms"])
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"{path}:{i} invalid time")
            rows[key] = elapsed
    sizes = 256, 512, 1024
    scenes = "flat", "step", "grid"
    runs = range(1, 12)
    if set(rows) != {(s, w, r) for s in scenes for w in sizes for r in runs}:
        raise ValueError("Expected 11 measurements per scene and size")
    for w in sizes:
        yield w, [median(rows[s, w, r] for r in runs) for s in scenes]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path(__file__).resolve().parents[2] /
                        "results" / "report-evidence" / "timing.csv")
    print("width,height,flat_ms,step_ms,grid_ms")
    for width, times in summarize(parser.parse_args().csv):
        print(width, width // 2, *(f"{value:.2f}" for value in times), sep=",")
