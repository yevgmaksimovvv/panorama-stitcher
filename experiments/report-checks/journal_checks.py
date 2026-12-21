"""Reproduce the individual investigations on fixed data. Requires Pillow."""
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, cos, pi, isclose
from pathlib import Path
from statistics import median, mean
from tempfile import TemporaryDirectory
import shutil
from PIL import Image
from check_rasters import DATA, check
from summarize_masks import summarize


def disconnects():
    """Connectivity after deleting vertices, without any re-estimation."""
    src = json.loads((DATA / "wall" / "report-excerpt.json").read_text(encoding="utf-8"))
    g = src["selected_pose_graph"]
    files = [int(f[-6:-4]) for f in g["components"][0]]
    adj = {v: set() for v in files}
    for p in g["pairs"]:
        if p["retained"]:
            i, j = (files[p[k + "_source"]] for k in ("first", "second"))
            adj[i].add(j)
            adj[j].add(i)
    if sum(map(len, adj.values())) != 28:
        raise ValueError("Check number of distinct edges")
    records = {}
    for k in range(5):
        cases = []
        for drop in combinations(sorted(files), k):
            rest = set(files).difference(drop)
            stack = [min(rest)]
            while stack:
                v = stack.pop()
                if v in rest:
                    rest.remove(v)
                    stack.extend(adj[v].intersection(rest))
            cases.append((drop, sorted(rest)))
        records[k] = {"all": len(cases), "disconnected": [d for d, r in cases if r]}
    return {"neighbours": {v: sorted(adj[v]) for v in sorted(files)}, "by_k": records}


def stats(arr):
    return [len(arr), mean(arr), median(arr), sorted(arr)[ceil(.95 * len(arr))-1]]


def raster(name):
    """Report source and latitude contributions and compare local transitions."""
    folder = DATA / name
    measured = check(folder)
    with Image.open(folder / "panorama.png") as img, Image.open(folder / "source-map.png") as labels:
        w, h = img.size
        rgb = img.convert("RGB").tobytes()
        owner = labels.getchannel("G").tobytes()
    counts, area = Counter(), Counter()
    belts = [0.] * 4
    jumps, local, by_pair = [], [], defaultdict(list)

    def delta(a, b):
        return sum(abs(rgb[3*a+n] - rgb[3*b+n]) for n in range(3)) / 3

    for y in range(h):
        c = Counter(owner[y*w:(y+1)*w])
        weight = 50/w * (cos(pi*y/h) - cos(pi*(y+1)/h))
        counts.update(c)
        for label, num in c.items():
            area[label] += weight*num
        belts[y*4//h] += weight*(w-c[0])
        for x in range(w):
            a = y*w+x
            if not owner[a]:
                continue
            for b, left, right in ((y*w+(x+1)%w, y*w+(x-1)%w, y*w+(x+2)%w),
                                   (a+w, a-w, a+2*w)):
                if b >= w*h or not owner[b] or owner[b] == owner[a]:
                    continue
                edge = delta(a, b)
                jumps.append(edge)
                pair = "-".join(map(str, sorted((owner[a], owner[b]))))
                by_pair[pair].append(edge)
                if (left >= 0 and right < w*h and owner[left] == owner[a]
                        and owner[right] == owner[b]):
                    local.append((edge, (delta(left, a) + delta(b, right)) / 2))
    if (len(jumps) != measured["seam_pairs"] or not isclose(sum(belts), measured["sphere_pct"])
            or not isclose(sum(area.values()), 100) or not isclose(100-area[0], sum(belts))):
        raise ValueError("Inconsistent totals")
    return {"sources": {q: [counts[q], 100*counts[q]/(w*h), area[q]] for q in sorted(counts)},
            "latitude_areas": belts, "overall": stats(jumps),
            "pairs": {p: stats(v) for p, v in sorted(by_pair.items())},
            "local": {"usable": len(local), "edge_mean": mean(a for a, _ in local),
                      "neighbour_mean": mean(b for _, b in local),
                      "median_difference": median(a-b for a, b in local),
                      "edge_larger": sum(a>b+1.e-9 for a, b in local)}}


def paired():
    """The same centre is used for both sizes. Differences are large minus small."""
    path = DATA / "matched-masks.csv"
    list(summarize(path))  # checks the complete set of centres and both sizes
    with path.open(encoding="utf-8-sig", newline="") as stream:
        samples = list(DictReader(stream))
    out = {}
    for region in ("floor", "shelves"):
        by_center = defaultdict(dict)
        for item in samples:
            if item["region"] == region:
                key = (int(item["x"]), int(item["y"]))
                by_center[key][int(item["side"])] = float(item["mae_ns"])
        diff = {center: v[17]-v[9] for center, v in by_center.items()}
        out[region] = {"larger": sum(d > 0 for d in diff.values()), "median": median(diff.values()),
                       "min": min(diff.values()), "max": max(diff.values()),
                       "examples": [[x, y, v[9], v[17]] for (x, y), v in sorted(by_center.items())]}
    return out


def file_hash(p):
    return sha256(p.read_bytes()).hexdigest()


def negative():
    """Modify isolated copies. Separate the mask/coverage test from file identity."""
    folder = DATA / "wall"
    expected = {p.name: file_hash(p) for p in folder.iterdir() if p.suffix == ".png"}
    trials = {}
    for task in ("control", "rgb", "alpha_mask", "zero_owner", "different_owner", "width", "area"):
        with TemporaryDirectory() as td:
            d = Path(td)
            for f in [*expected, "audit.json"]:
                shutil.copyfile(folder / f, d / f)
            if task == "area":
                report = json.loads((d / "audit.json").read_text(encoding="utf-8"))
                report["measured_pct"] += .1
                (d / "audit.json").write_text(json.dumps(report), encoding="utf-8")
            elif task != "control":
                name = {"alpha_mask": "observation-alpha.png", "rgb": "panorama.png"}.get(task, "source-map.png")
                with Image.open(d / name) as src:
                    copy = src.copy()
                a = copy.getpixel((0, 0))
                if task == "width":
                    copy = copy.crop((0, 0, copy.width-1, copy.height))
                elif task == "alpha_mask":
                    copy = copy.convert("L")
                    copy.putpixel((0, 0), 0)
                elif task == "rgb":
                    copy.putpixel((0, 0), (a[0] ^ 1, *a[1:]))
                else:
                    if not a[1]:
                        raise ValueError("Need a non-zero label")
                    copy.putpixel((0, 0), (a[0], 0 if task == "zero_owner" else 1 + a[1] % 8, *a[2:]))
                copy.save(d / name)
            same = all(file_hash(d / f) == h for f, h in expected.items())
            try:
                check(d)
            except ValueError as exc:
                message = str(exc).replace(str(d), "copy")
            else:
                message = "ok"
            trials[task] = {"png_identical": same, "structure": message,
                            "accepted": same and message == "ok"}
            if trials[task]["accepted"] != (task == "control"):
                raise ValueError(f"Unexpected acceptance for {task}")
    return trials


if __name__ == "__main__":
    print(json.dumps({"graph": disconnects(), "wall": raster("wall"), "only": raster("only-08-09"),
                      "paired": paired(), "negative": negative()}, indent=2, allow_nan=False))
