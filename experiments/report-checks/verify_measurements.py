#!/usr/bin/env python3
"""Check consistency of the archived measurements. Does not run the stitcher
or recompute hashes, masks or image metrics from the original photos.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "results" / "panorama-gap-theory"
COVERAGE = "measured_solid_angle_pct"
SERIES = {"Stowe": 9, "Maynooth": 4, "Sigma": 5, "Road": 7, "Square": 11}
FIXED = ("Stowe", "Maynooth", "Sigma")
PREVIEW = "synthetic_review_only"


def check(ok, where, reason):
    if not ok:
        raise ValueError(f"{where}: {reason}")


def read_csv(path, columns):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        check(len(set(headers)) == len(headers) and set(columns.split()) <= set(headers),
              path, "missing or duplicate columns")
        for row in reader:
            location = f"{path.name}:{reader.line_num}"
            check(None not in row and None not in row.values(), location, "wrong field count")
            row["_at"] = location
            rows.append(row)
    check(rows, path, "empty data")
    return rows


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        check(key not in obj, "inputs-62.json", f"duplicate key {key!r}")
        obj[key] = value
    return obj


def reject_nonfinite(value):
    raise ValueError(f"inputs-62.json: invalid JSON number {value}")


def number(row, field, high=100, integer=False):
    raw = row[field]
    try:
        value = int(raw) if integer else float(raw)
    except ValueError:
        raise ValueError(f"{row['_at']}: invalid {field}={raw!r}") from None
    check(0 <= value <= high, row["_at"], f"{field} out of range ({raw!r})")
    return value


def count(row, field, high=10**9):
    return number(row, field, high, integer=True)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value)


def check_run(row):
    at, status, preview = row["_at"], row["status"], row["preview_status"]
    check(valid_hash(row["report_sha256"]), at, "invalid report hash")
    if status in ("refused_insufficient_input", "refused_geometry_unverified"):
        check(all(not row[k] for k in (COVERAGE, "strict_sha256", "preview_status",
                                       "preview_pixels", "methods")), at, "values without raster")
        check((status == "refused_insufficient_input") == (count(row, "remaining") == 1),
              at, "inconsistent refusal")
        return
    check(count(row, "remaining") >= 2 and valid_hash(row["strict_sha256"]),
          at, "invalid raster provenance")
    area = number(row, COVERAGE)
    pixels = count(row, "preview_pixels", 1024 * 512)
    check((preview == PREVIEW) == (pixels > 0), at, "preview size/status mismatch")
    if area == 100:
        check(status == "no_synthesis_needed" and preview == "no_missing_rays"
              and not row["methods"], at, "inconsistent complete raster")
    else:
        check(status == "refused_full_sphere" and preview in {
            PREVIEW, "insufficient_support_for_full_preview", "not_all_views_bound",
            "geometry_not_confirmed", "visibility_not_confirmed"
        }, at, "inconsistent partial raster")


def check_manifest(rows, manifest):
    name = "inputs-62.json"
    check(isinstance(manifest, dict) and isinstance(manifest.get("runs"), dict)
          and all(valid_hash(manifest.get(k)) for k in ("binary_sha256", "model_sha256")),
          name, "invalid manifest or hashes")
    runs = manifest["runs"]
    check(len(rows) == len(runs) == 62 and set(runs) == {r["case"] for r in rows},
          name, "expected 62 matching unique cases")
    controls = {}
    args = None
    for row in rows:
        series, case, at = row["series"], row["case"], row["_at"]
        check(series in SERIES and case.strip(), at, "unknown series or empty case")
        run = runs[case]
        check(isinstance(run, dict) and isinstance(run.get("inputs"), dict)
              and isinstance(run.get("args"), list), at, "invalid run")
        if args is None:
            args = run["args"]
        check(args and args == run["args"] and all(isinstance(a, str) and a for a in args)
              and args[0] == "panorama_fisheye" and args[-2:] == ["NEW_OUTPUT", "SURVIVORS"]
              and args.count("--sphere-width") == 1
              and ("--sphere-width", "1024") in zip(args, args[1:]),
              at, "unexpected or inconsistent command arguments")
        inputs = run["inputs"]
        check(all(k.lower().endswith(".jpg") and valid_hash(v) for k, v in inputs.items()),
              at, "invalid JPEG name or digest")
        lost = count(row, "omitted")
        check(0 < len(inputs) == count(row, "remaining") == SERIES[series] - lost,
              at, "inconsistent input count")
        if lost == 0:
            check(series not in controls, at, "duplicate control")
            controls[series] = inputs
        check_run(row)
    check(set(controls) == set(SERIES), name, "missing control")
    seen = set()
    for row in rows:
        series = row["series"]
        inputs = runs[row["case"]]["inputs"]
        check(inputs.items() <= controls[series].items(), row["_at"], "JPEG differs from control")
        # A survivor count by itself cannot detect a swap of two cases.
        names = sorted(controls[series])
        omitted = [i for i, fn in enumerate(names, 1) if fn not in inputs]
        case = row["case"]
        if series == "Stowe":
            label = {"stowe-wall": "6", "stowe-nine-complete": ""}.get(
                case, case.partition("-")[2])
            expected = ([int(x) for x in re.findall(r"\d+", label)]
                        if case.startswith(("pair-", "omit-")) else
                        [int(x) for x in label if x.isdigit()])
        elif series in ("Road", "Square"):
            expected = [int(x) for x in re.findall(r"\d+", case.partition("-omit-")[2])]
        else:
            expected = [i for i, fn in enumerate(names, 1) if fn[-8:-4] in case]
        check(omitted == expected, row["_at"], f"omitted files disagree with {case}")
        key = (series, frozenset(inputs))
        check(key not in seen, row["_at"], "duplicate survivor set")
        seen.add(key)
    return controls


def summarize(rows):
    areas = [number(r, COVERAGE) for r in rows if r[COVERAGE]]
    full = areas.count(100)
    return dict(cases=len(rows), full=full, partial=len(areas)-full,
                no_raster=len(rows)-len(areas),
                review_only=sum(r["preview_status"] == PREVIEW for r in rows),
                measured_min_median_max_pct=([round(f(areas), 2) for f in (min, median, max)]
                                             if areas else None))


def observed_limits(rows, limits):
    by_lost = {}
    for row in limits:
        at, lost = row["_at"], count(row, "stowe_missing", SERIES["Stowe"] - 1)
        check(lost not in by_lost, at, "duplicate loss count")
        data = summarize([r for r in rows if r["series"] == "Stowe" and count(r, "omitted") == lost])
        check(data["cases"] == count(row, "cases")
              and data["full"] + data["partial"] == count(row, "with_png")
              and data["review_only"] == count(row, "complete_synthetic_previews"),
              at, "counts disagree with sphere-62.csv")
        actual = [number(row, k) if row[k] else None for k in ("min_pct", "median_pct", "max_pct")]
        check(actual == (data["measured_min_median_max_pct"] or [None]*3),
              at, "coverage disagrees with sphere-62.csv")
        by_lost[lost] = data
    check(set(by_lost) == set(range(SERIES["Stowe"])), "observed-limits.csv", "missing rows")
    return by_lost


def fixed_geometry(controls, rows):
    counts = {s: 0 for s in FIXED}
    seen = set()
    for row in rows:
        at, series = row["_at"], row["series"]
        check(series in FIXED, at, "unknown fixed-pose series")
        size = len(controls[series])
        lost = count(row, "lost", size-1)
        check((series, lost) not in seen, at, "duplicate loss count")
        seen.add((series, lost))
        n = count(row, "n")
        check(n == math.comb(size, lost), at, "wrong number of subsets")
        counts[series] += n
        lo, mid, hi = (number(row, k) for k in ("min", "median", "max"))
        # Medians in the source are rounded more coarsely than the extrema.
        check(lo <= hi and lo-0.0000051 <= mid <= hi+0.0000051, at, "invalid extrema")
        complete = count(row, "complete_grid", n)
        check(complete <= count(row, "no_new_holes", n)
              and (complete > 0) == (hi == 100) and (complete == n) == (lo == 100),
              at, "inconsistent full grids")
        labels = [re.search(r"(\d+)\.jpg$", fn, re.I) for fn in controls[series]]
        check(None not in labels, at, "invalid control filename")
        ids = {m.group(1) for m in labels}
        check(len(ids) == size, at, "non-unique frame identifiers")
        for field in ("best_omitted", "worst_omitted"):
            for alternative in row[field].split(";"):
                parts = [] if alternative == "none" else alternative.split("+")
                check(len(parts) == len(set(parts)) == lost and set(parts) <= ids,
                      at, f"invalid {field}")
    for series, total in counts.items():
        check(total == 2**len(controls[series])-1, "geometric-limits.csv", f"incomplete {series}")
    return dict(subsets=sum(counts.values()), by_series=counts)


def seams(rows):
    results = {}
    for row in rows:
        name, at = row["case"], row["_at"]
        check(name not in results, at, "duplicate case")
        before, after = (number(row, k, 255) for k in ("camera_before", "camera_after"))
        changed = count(row, "changed_px", 4096 * 2048)
        maximum = count(row, "max_change", 10)
        check(before > 0 and count(row, "outside") == 0 and bool(maximum) == bool(changed),
              at, "zero baseline or inconsistent changes")
        strong_before = number(row, "strong_before", 255)
        strong_after = number(row, "strong_after", 255)
        fill_before = number(row, "fill_before", 255)
        fill_after = number(row, "fill_after", 255)
        check(name != "square" or fill_before == fill_after == 0, at, "unexpected fill in square")
        decrease = 100*(before-after)/before
        check(math.isfinite(decrease), at, "unrepresentable percentage")
        results[name] = dict(before=before, after=after, decrease_pct=round(decrease, 2),
                             strong_delta=round(strong_after-strong_before, 5))
    check(set(results) == {"stowe", "square", "road", "together", "apart", "trio"},
          "seams-4k.csv", "unexpected cases")
    return results


def masks(rows):
    results = {}
    for row in rows:
        name, method, at = row["test"], row["method"], row["_at"]
        pixels = count(row, "pixels")
        test = results.setdefault(name, dict(pixels=pixels, methods={}))
        check(pixels > 0 and pixels == test["pixels"] and method not in test["methods"],
              at, "mask size or duplicate method")
        check(count(row, "edits_outside_mask") == count(row, "unfilled_inside") == 0,
              at, "mask integrity violated")
        p, r, f = (number(row, k, 1) for k in ("precision", "recall", "F1"))
        check(abs(f - (2*p*r/(p+r) if p+r else 0)) <= 1e-8, at, "inconsistent F1")
        test["methods"][method] = dict(F1=round(f, 4), MAE=round(number(row, "mae", 255), 3))
    check(set(results) == {"parquet", "window", "frame", "parabola"}
          and all(set(t["methods"]) == {"hermite", "matched-chord", "shared-quadratic",
                                          "straight", "unguided"} for t in results.values()),
          "derivatives.csv", "unexpected mask or method set")
    return results


def verify(data):
    data = Path(data)
    rows = read_csv(data/"sphere-62.csv", "series case omitted remaining status measured_solid_angle_pct "
                    "preview_status methods preview_pixels strict_sha256 report_sha256")
    manifest = json.loads((data/"inputs-62.json").read_text(encoding="utf-8-sig"),
                          object_pairs_hook=unique_object, parse_constant=reject_nonfinite)
    controls = check_manifest(rows, manifest)
    observed = read_csv(data/"observed-limits.csv", "stowe_missing cases with_png min_pct median_pct "
                        "max_pct complete_synthetic_previews")
    geometry = read_csv(data/"geometric-limits.csv", "series lost n min median max no_new_holes "
                        "complete_grid best_omitted worst_omitted")
    seam_rows = read_csv(data/"seams-4k.csv", "case camera_before camera_after fill_before fill_after "
                         "strong_before strong_after changed_px outside max_change")
    mask_rows = read_csv(data/"derivatives.csv", "test method pixels mae precision recall F1 "
                         "edits_outside_mask unfilled_inside")
    return {
        "scope": "archived CSV and manifest consistency only; no image processing or rerun",
        "coverage": {"all": summarize(rows),
                     "controls": summarize([r for r in rows if not count(r, "omitted")]),
                     "with_losses": summarize([r for r in rows if count(r, "omitted")])},
        "stowe_by_missing": observed_limits(rows, observed),
        "fixed_pose_visibility_only": fixed_geometry(controls, geometry),
        "camera_seams_4k": seams(seam_rows),
        "mask_metrics": masks(mask_rows)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.data), allow_nan=False, sort_keys=True))
    except (OSError, ValueError, csv.Error, RecursionError) as error:
        print(f"Measurement check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
