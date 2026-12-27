"""Exercise the CLI against private copies of a captured export. No stitching."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zlib

from baseline import read, save, sha


def check(snapshot, probe, tmp):
    cli = [sys.executable, Path(__file__).with_name("baseline.py")]
    source = shutil.copytree(snapshot, tmp / "source")
    other = tmp / "other"
    run = read(source / "run.json")
    # Keep decoded samples and decisions identical. Add an ancillary PNG chunk
    # to the review mask, which is not part of the viewer's selected image.
    mask = source / "export-review.png"
    raw = mask.read_bytes()
    text = b"tEXtComment\0snapshot test"
    chunk = (len(text) - 4).to_bytes(4, "big") + text + zlib.crc32(text).to_bytes(4, "big")
    mask.write_bytes(raw[:-12] + chunk + raw[-12:])
    view = source / "spherical-view.txt"
    view.write_bytes(view.read_bytes() + b"\n")
    for path in (mask, view):
        run["output"]["result/" + path.name] = sha(path)
    save(source / "run.json", run)
    subprocess.run([*cli, "capture", "--scene", run["scene"], "--inputs", source / "inputs.json",
                    "--result", source, "--run-json", source / "run.json",
                    "--probe", probe, "--output", other], check=True)

    compare = [*cli, "compare", snapshot, other]
    subprocess.run(compare, check=True)
    alternate = read(other / "capture.json")
    for name in ("capture.json", "run.json", mask.name, view.name):
        shutil.copyfile(snapshot / name, other / name)
        result = subprocess.run(compare, capture_output=True, text=True)
        if result.returncode == 0 or "Invalid or incomplete measurement" not in result.stderr:
            raise RuntimeError(f"Expected archive integrity error after replacing {name}")
        print(f"Rejected mismatched {name}")
        if name == "capture.json":
            save(other / name, alternate)
        else:
            shutil.copyfile(source / name, other / name)
    subprocess.run(compare, check=True)


if __name__ == "__main__":
    snapshot, probe = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir=snapshot.parent) as tmp:
        check(snapshot, probe, Path(tmp))
