"""Independent NumPy oracle and visual evidence; never used by the C++ algorithm library."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 3e-7


def load_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError(f"Not a scalar PFM: {path}")
        width, height = map(int, stream.readline().split())
        scale = float(stream.readline())
        dtype = "<f4" if scale < 0 else ">f4"
        pixels = np.frombuffer(stream.read(), dtype=dtype)
        if pixels.size != width * height or abs(scale) != 1:
            raise ValueError(f"Invalid PFM size/scale: {path}")
        return np.flipud(pixels.reshape(height, width)).copy()


def reference_luminance(rgb: np.ndarray) -> np.ndarray:
    code = rgb.astype(np.float64) / 255
    linear = np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)
    return (linear @ np.array([0.2126, 0.7152, 0.0722])).astype(np.float32)


def correlate(image: np.ndarray, kernel: np.ndarray, border: str) -> np.ndarray:
    """Independent dense reference, including the full 2-D Gaussian kernel."""
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(
        image.astype(np.float64),
        ((ry, ry), (rx, rx)),
        mode="reflect" if border == "reflect101" else "edge",
    )
    output = np.zeros(image.shape, dtype=np.float64)
    for y in range(kernel.shape[0]):
        for x in range(kernel.shape[1]):
            output += kernel[y, x] * padded[y : y + image.shape[0], x : x + image.shape[1]]
    return output.astype(np.float32)


def reference_fields(rgb: np.ndarray, sigma: float, radius: int, border: str) -> dict:
    gray = reference_luminance(rgb)
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    gaussian /= gaussian.sum()
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8
    ky = kx.T
    gx, gy = correlate(gray, kx, border), correlate(gray, ky, border)
    return {
        "gray": gray,
        "gaussian": correlate(gray, gaussian, border),
        "sobel_x": gx,
        "sobel_y": gy,
        "sobel_magnitude": np.hypot(gx, gy).astype(np.float32),
        "sobel_direction": np.arctan2(gy, gx).astype(np.float32),
        "laplacian": correlate(gray, np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]), border),
    }


def compare_case(binary: Path, image_path: Path, output: Path, border: str) -> dict:
    subprocess.run(
        [str(binary), str(image_path), str(output), "--sigma", "1.6", "--border", border],
        check=True,
        timeout=120,
        capture_output=True,
        text=True,
    )
    meta = json.loads((output / "metrics.json").read_text())
    with Image.open(image_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    with Image.open(output / "input.png") as decoded:
        np.testing.assert_array_equal(np.asarray(decoded), rgb)
    expected = reference_fields(rgb, meta["sigma"], meta["radius"], border)
    errors = {}
    for name, reference in expected.items():
        actual = load_pfm(output / f"{name}.pfm")
        if actual.shape != reference.shape or not np.isfinite(actual).all():
            raise AssertionError(f"Invalid field shape/values: {name}")
        difference = actual.astype(np.float64) - reference
        if name == "sobel_direction":
            # Angle is undefined where the gradient is zero. Compare circular distance elsewhere.
            difference = np.arctan2(np.sin(difference), np.cos(difference))
            difference = difference[expected["sobel_magnitude"] > 1e-8]
            tolerance = 5e-7
        else:
            tolerance = TOLERANCE
        error = float(np.max(np.abs(difference), initial=0))
        errors[name] = error
        if error > tolerance:
            raise AssertionError(f"{image_path.name}/{border}/{name}: error {error} > {tolerance}")
    if meta["fields"]["laplacian"]["minimum"] >= 0 or meta["fields"]["laplacian"]["maximum"] <= 0:
        raise AssertionError("Signed Laplacian response was lost on a real image")
    return {
        "photo": image_path.name,
        "border": border,
        "maximum_absolute_errors": errors,
        "dimensions": [meta["width"], meta["height"]],
        "compute_ms": meta["compute_milliseconds"],
    }


def check_failure_paths(binary: Path, output: Path) -> int:
    photo = ROOT / "data/real/coffee.png"
    failures = [
        [str(photo), str(output / "bad-sigma"), "--sigma", "0"],
        [str(photo), str(output / "bad-nan"), "--sigma", "nan"],
        [str(photo), str(output / "bad-border"), "--border", "bogus"],
        [str(photo), str(output / "bad-option"), "--wrong", "1"],
        [str(photo), str(photo.parent)],
        [str(output / "not-existing.png"), str(output / "bad-input")],
    ]
    with tempfile.TemporaryDirectory(prefix="panorama-io-") as temporary:
        directory = Path(temporary)
        alpha = directory / "alpha.png"
        sixteen = directory / "sixteen.png"
        Image.new("RGBA", (4, 4), (255, 0, 0, 100)).save(alpha)
        Image.fromarray(np.full((4, 4), 32768, dtype=np.uint16)).save(sixteen)
        failures += [
            [str(alpha), str(output / "bad-alpha")],
            [str(sixteen), str(output / "bad-sixteen")],
        ]
        for arguments in failures:
            process = subprocess.run(
                [str(binary), *arguments], capture_output=True, text=True, timeout=10
            )
            if process.returncode != 2 or not process.stderr.startswith("panorama_step01:"):
                raise AssertionError(
                    f"Expected clear input rejection: {arguments}: {process.stderr}"
                )
        jpeg = directory / "photo.jpg"
        with Image.open(photo) as source:
            source.save(jpeg, quality=95)
        subprocess.run(
            [str(binary), str(jpeg), str(output / "jpeg-smoke")],
            check=True,
            capture_output=True,
            timeout=120,
        )
        # JPEG decoding is codec-dependent; compare the documented dimensions, not byte equality.
        meta = json.loads((output / "jpeg-smoke/metrics.json").read_text())
        if [meta["width"], meta["height"]] != [600, 400]:
            raise AssertionError("JPEG input dimensions were not preserved")
    return len(failures) + 1


def font(size: int) -> ImageFont.ImageFont:
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_evidence(output: Path, photos: list[str]) -> None:
    labels = [
        ("input", "Original RGB"),
        ("gray", "Linear luminance / sRGB display"),
        ("gaussian", "Gaussian sigma 1.6 px"),
        ("sobel_x", "Sobel dx: blue - / red +"),
        ("sobel_y", "Sobel dy: blue - / red +"),
        ("sobel_magnitude", "Sobel magnitude"),
        ("sobel_direction", "Direction hue / magnitude brightness"),
        ("laplacian", "Laplacian: blue - / red +"),
    ]
    tile_w, tile_h = 340, 300
    for photo in photos:
        case = output / "reflect101" / photo
        sheet = Image.new("RGB", (tile_w * 3, tile_h * 3 + 84), "#f4f4f4")
        draw = ImageDraw.Draw(sheet)
        draw.text((18, 12), f"Step 01 / {photo} / reflect101", font=font(24), fill="#161616")
        draw.text(
            (18, 46),
            "C++ results; signed float32 PFM verified against independent NumPy",
            font=font(16),
            fill="#404040",
        )
        for i, (name, label) in enumerate(labels):
            x, y = i % 3 * tile_w, i // 3 * tile_h + 84
            draw.text((x + 10, y + 6), label, font=font(16), fill="#161616")
            with Image.open(case / f"{name}.png") as source:
                image = ImageOps.contain(source.convert("RGB"), (tile_w - 20, tile_h - 46))
            sheet.paste(image, (x + (tile_w - image.width) // 2, y + 36))
        x, y = 2 * tile_w + 14, 2 * tile_h + 110
        draw.multiline_text(
            (x, y),
            "Scales differ per field.\nWhite = signed zero.\nBlack = zero magnitude.\n"
            "PFM = unclipped numeric data.\n\nSee metrics.json / verification.json\n"
            "for scales and pixel errors.",
            font=font(17),
            fill="#303030",
            spacing=8,
        )
        sheet.save(output / f"{photo}-evidence.png")
    overview = Image.new("RGB", (1500, len(photos) * 260 + 70), "#f4f4f4")
    draw = ImageDraw.Draw(overview)
    draw.text(
        (18, 14), "Step 01 - real photographs / custom C++ filters", font=font(28), fill="#161616"
    )
    columns = [
        ("input", "RGB input"),
        ("gray", "Grayscale"),
        ("gaussian", "Gaussian 1.6 px"),
        ("sobel_magnitude", "Sobel magnitude"),
        ("laplacian", "Signed Laplacian"),
    ]
    for row, photo in enumerate(photos):
        for col, (name, label) in enumerate(columns):
            x, y = col * 300, row * 260 + 70
            draw.text((x + 10, y + 4), f"{photo}: {label}", font=font(16), fill="#161616")
            with Image.open(output / "reflect101" / photo / f"{name}.png") as source:
                image = ImageOps.contain(source.convert("RGB"), (280, 215))
            overview.paste(image, (x + (300 - image.width) // 2, y + 32))
    overview.save(output / "overview.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/debug/panorama_step01")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/step-01")
    arguments = parser.parse_args()
    binary, output = arguments.binary.resolve(), arguments.output.resolve()
    manifest = json.loads((ROOT / "data/real/manifest.json").read_text())
    for entry in manifest["images"]:
        actual = hashlib.sha256((ROOT / "data/real" / entry["file"]).read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise AssertionError(f"Fixture checksum mismatch: {entry['file']}")
    cases = []
    for border in ("reflect101", "replicate"):
        for entry in manifest["images"]:
            name = Path(entry["file"]).stem
            cases.append(
                compare_case(
                    binary, ROOT / "data/real" / entry["file"], output / border / name, border
                )
            )
    failures_checked = check_failure_paths(binary, output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "passed",
        "oracle": "independent dense 2-D NumPy reference",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": pillow_version,
        "platform": platform.platform(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "ordinary_field_absolute_tolerance": TOLERANCE,
        "direction_circular_tolerance_radians": 5e-7,
        "io_cli_cases": failures_checked,
        "cases": cases,
        "source_manifest": manifest,
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    render_evidence(output, [Path(entry["file"]).stem for entry in manifest["images"]])
    print(
        json.dumps(
            {
                "status": report["status"],
                "real_photo_border_cases": len(cases),
                "fields_compared": len(cases) * 7,
                "io_cli_cases": failures_checked,
                "maximum_ordinary_field_error": max(
                    error
                    for case in cases
                    for name, error in case["maximum_absolute_errors"].items()
                    if name != "sobel_direction"
                ),
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
