"""Exercise the CLI against private copies of a captured export. No stitching."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zlib

from baseline import decode, read, same_json, save, sha


def check_json():
    if same_json([{"decision": [True, False]}], [{"decision": [1, 0]}]) or same_json(1, 1.0):
        raise RuntimeError("Decision type change missed")
    if not same_json({"a": 0, "b": 1}, {"b": 1, "a": 0}):
        raise RuntimeError("Field order must not affect decisions")
    for value in ("NaN", "Infinity", "-Infinity", "1e9999", '{"a":1,"a":2}'):
        try:
            decode('{"decision":[' + value + ']}')
        except ValueError:
            continue
        raise RuntimeError(f"Accepted invalid JSON measurement: {value}")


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
    capture = [*cli, "capture", "--scene", run["scene"], "--inputs", source / "inputs.json",
               "--result", source, "--run-json", source / "run.json", "--probe", probe, "--output"]
    subprocess.run([*capture, other], check=True)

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

    # Reproduce a changed decision with the same numerical value, including
    # a nested change. First mix the snapshot, then capture a coherent run.
    status, report = alternate["status"], alternate["report"]
    flag = "registered_nadir_view"
    if isinstance(status.get(flag), bool):
        status[flag] = int(status[flag])
    else:
        flag = "opaque_pixels"
        status[flag] = float(status[flag])
    report["basis_review"]["nonopaque_pixels"] = float(report["basis_review"]["nonopaque_pixels"])
    save(other / "capture.json", alternate)
    mixed = subprocess.run(compare, capture_output=True, text=True)
    if not mixed.returncode or "Inconsistent snapshot" not in mixed.stderr:
        raise RuntimeError("Accepted mixed decision types")

    for name, value in (("status.json", status), ("export-report.json", report)):
        save(source / name, value)
        run["output"]["result/" + name] = sha(source / name)
    save(source / "run.json", run)
    typed = tmp / "typed"
    subprocess.run([*capture, typed], check=True)
    result = subprocess.run([*cli, "compare", snapshot, typed], capture_output=True, text=True)
    if result.returncode != 1 or decode(result.stdout)["changed"] != ["report.basis_review", "status." + flag]:
        raise RuntimeError("Expected type changes in both decision files")
    print(result.stdout.strip())


if __name__ == "__main__":
    check_json()
    snapshot, probe = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir=snapshot.parent) as tmp:
        check(snapshot, probe, Path(tmp))
