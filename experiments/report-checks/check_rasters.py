"""Recompute coverage and RGB transitions from two archived exports. Requires Pillow."""
import json
from pathlib import Path
from math import sin, pi, isclose
from hashlib import sha256
from statistics import mean, median
from PIL import Image

DATA = Path(__file__).resolve().parents[2] / "results" / "report-evidence"


def check(path):
    audit = json.loads((path / "audit.json").read_text(encoding="utf-8"))
    image = path / "panorama.png"
    if sha256(image.read_bytes()).hexdigest() != audit["primary"]:
        raise ValueError(f"{path}: wrong panorama")
    with Image.open(image) as base, Image.open(path / "source-map.png") as labels, \
            Image.open(path / "observation-alpha.png") as observed:
        w, h = base.size
        if w != 2 * h or labels.size != (w, h) or observed.size != (w, h):
            raise ValueError("Inconsistent dimensions")
        owner = labels.getchannel("G").tobytes()
        alpha = base.getchannel("A").tobytes()
        pixels = base.convert("RGB").tobytes()
        if alpha != observed.convert("L").tobytes() or alpha != bytes(255 if v else 0 for v in owner):
            raise ValueError("Observation, alpha and owner disagree")
    area = 0.0
    jumps = []
    wrapped = 0
    for y in range(h):
        visible = alpha[w*y:w*(y+1)].count(255)
        area += visible * (sin(pi*(.5-y/h)) - sin(pi*(.5-(y+1)/h)))
        for x in range(w):
            i = y*w + x
            if not owner[i]:
                continue
            right = y*w + (x+1) % w
            for j in (right, i+w):
                if j >= w*h or not owner[j] or owner[i] == owner[j]:
                    continue
                wrapped += int(j == right and x == w-1)
                jumps.append(sum(abs(pixels[3*i+k] - pixels[3*j+k]) for k in range(3)) / 3)
    pct = 50*area/w
    if not isclose(pct, audit["measured_pct"], abs_tol=1e-8) or alpha.count(255) != audit["visible_pixels"]:
        raise ValueError("Incorrect coverage")
    return dict(observed=alpha.count(255), sphere_pct=pct, seam_pairs=len(jumps),
                across_meridian=wrapped, mean_rgb=mean(jumps) if jumps else None,
                median_rgb=median(jumps) if jumps else None)


if __name__ == "__main__":
    print(json.dumps({s: check(DATA / s) for s in ("wall", "only-08-09")}, indent=2))
