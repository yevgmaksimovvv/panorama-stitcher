"""Controlled validation of missing squares on known Stowe pixels. CSV to stdout."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "report-evidence" / "wall"
X = (680, 710, 750, 780, 825)
Y = {"floor": (399, 421, 443), "shelves": (220, 242, 264)}
SIZES = (9, 17)


def load():
    src = ROOT / "panorama.png"
    key = json.loads((ROOT / "audit.json").read_text(encoding="utf-8"))["primary"]
    if sha256(src.read_bytes()).hexdigest() != key:
        raise ValueError("Panorama does not match the audit")
    rgba = cv.imread(str(src), cv.IMREAD_UNCHANGED)
    owner = cv.imread(str(ROOT / "source-map.png"), cv.IMREAD_COLOR)
    if rgba.shape != (512, 1024, 4) or owner.shape != (512, 1024, 3):
        raise ValueError("Unexpected input dimensions")
    return rgba[:, :, :3].copy(), rgba[:, :, 3], owner[:, :, 1]


def measurements():
    image, alpha, owner = load()
    for scene, heights in Y.items():
        used = np.zeros_like(alpha)
        for y in heights:
            for x in X:
                area = np.s_[y-13:y+14, x-13:x+14]
                if (not np.all(alpha[area] == 255) or not owner[y, x] or
                        not np.all(owner[area] == owner[y, x])):
                    raise ValueError(f"Unobserved or mixed neighbourhood {x},{y}")
                for side in SIZES:
                    r = side // 2
                    hole = np.s_[y-r:y+r+1, x-r:x+r+1]
                    if side == max(SIZES):
                        if used[hole].any():
                            raise ValueError("Overlapping samples")
                        used[hole] = 1
                    mask = np.zeros_like(alpha)
                    mask[hole] = 255
                    ring = cv.dilate(mask, np.ones((3, 3), np.uint8)) > mask
                    baseline = np.median(image[ring], axis=0)
                    target = image[hole].astype(np.float64)
                    damaged = image.copy()
                    damaged[hole] = 0
                    restored = cv.inpaint(damaged, mask, 3., cv.INPAINT_NS)
                    damaged[hole] = 255
                    control = cv.inpaint(damaged, mask, 3., cv.INPAINT_NS)
                    if not np.array_equal(restored, control):
                        raise ValueError("Result depends on erased colours")
                    diff = cv.absdiff(restored, image)
                    if np.any(diff[mask == 0]):
                        raise ValueError("Pixels outside the mask were modified")
                    yield (scene, x, y, side, side**2,
                           f"{np.abs(target-baseline).mean():.6f}",
                           f"{diff[hole].mean():.6f}")


if __name__ == "__main__":
    csvout = csv.writer(sys.stdout, lineterminator="\n")
    csvout.writerow(("region", "x", "y", "side", "pixels", "mae_median", "mae_ns"))
    csvout.writerows(measurements())
