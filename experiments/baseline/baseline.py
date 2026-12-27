"""Private, out-of-tree measurements for a clean Release build."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import statistics
import subprocess as sp
import sys
import time


def finite_number(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {token}")
    return number


def unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON field")
    return result


def decode(raw):
    return json.loads(raw, parse_constant=finite_number, parse_float=finite_number,
                      object_pairs_hook=unique_object)


def read(path):
    return decode(path.read_bytes())


def same_json(a, b):
    # Python equates True, 1 and 1.0, including inside lists and dictionaries.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def build_info(build):
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    source = Path(next(s.split("=", 1)[1] for s in cache if s.startswith("CMAKE_HOME_DIRECTORY:")))
    require("CMAKE_BUILD_TYPE:STRING=Release" in cache, "Expected Release")
    git = ["git", "-C", source]
    require(not sp.check_output(git + ["status", "--porcelain"]), "Expected clean source")
    revision = sp.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    return source, revision


def inventory(args):
    build = args.build
    source, revision = build_info(build)
    listing = read(args.tests)
    tests = listing["tests"]
    require(tests and str(source / "CMakeLists.txt") in listing["backtraceGraph"]["files"],
            "Empty or unrelated CTest inventory")
    for filename in ("CMakeCache.txt", "compile_commands.json"):
        shutil.copyfile(build / filename, args.output / filename)
    shutil.copyfile(args.tests, args.output / "registered.json")
    compiler = shlex.split(read(build / "compile_commands.json")[0]["command"])[0]
    info = dict(revision=revision, platform=platform.platform(), python=sys.version,
                versions={tool: sp.check_output([tool, "--version"], text=True)
                          for tool in (compiler, "cmake", "ctest")},
                data={str(f.relative_to(source)): sha(f) for f in sorted((source / "data").rglob("*"))
                      if f.is_file()},
                registered=[t["name"] for t in tests],
                no_command=[t["name"] for t in tests if not t.get("command")],
                disabled=[t["name"] for t in tests if any(
                    p["name"] == "DISABLED" and p["value"] for p in t.get("properties", []))])
    save(args.output / "inventory.json", info)


def features(args):
    build, out = args.build, args.output
    source, revision = build_info(build)
    # Reuse the target's compiler, include paths, optimization, arch and SDK.
    unit, = [c for c in read(build / "compile_commands.json")
             if Path(c["file"]) == source / "src/oriented_matching.cpp"]
    cmd = shlex.split(unit["command"])
    flags = cmd[:cmd.index("-o")]
    libs = [build / f"libpanorama_{name}.a" for name in ("codecs", "core")]
    probe = Path(__file__).with_name("probe.cpp").resolve()
    common = flags + ["-I", source / "third_party/stb", probe]
    obj = out / "original.o"
    commands = [
        common + libs + ["-o", out / "probe"],
        flags + ["-Dextract_oriented_features=original_extract", "-c", unit["file"], "-o", obj],
        common + ["-DCOUNT_EXTRACTIONS", obj] + libs + ["-o", out / "count"],
    ]
    info = dict(revision=revision, files={str(f): sha(f) for f in [*libs, probe, Path(__file__)]},
                commands=[list(map(str, c)) for c in commands])
    save(out / "build.json", info)
    for command in commands:
        sp.run(command, cwd=out, check=True)
    for n in ("5", "15"):
        result = {}
        for name in ("probe", "count"):
            measurements = [decode(sp.check_output([out / name, n])) for _ in range(4)]
            times = [r.pop("timings") for r in measurements]
            require(all(same_json(r, measurements[0]) for r in measurements), "Unstable decisions or counters")
            samples = times[1:]
            summary = {}
            for key in samples[0]:
                values = [s[key] for s in samples]
                summary[key] = dict(min=min(values), median=statistics.median(values), max=max(values))
            result[name] = dict(metrics=measurements[0], warmup=times[0], samples=samples, summary=summary)
        counted = result["count"]["metrics"]
        require(all(same_json(counted[k], v) for k, v in result["probe"]["metrics"].items()),
                "Probe changed geometry decisions or retained features")
        save(out / f"series-{n}.json", result)


def inputs(args):
    paths = read(args.inputs)[args.scene]
    counts = {"passage": 5, "stowe": 9, "louvre": 5}
    require(len(paths) == len(set(paths)) == counts[args.scene]
            and all(Path(p).is_absolute() and Path(p).suffix.lower() in (".jpg", ".jpeg") for p in paths),
            "Expected complete ordered list of absolute JPEG paths")
    return [dict(path=p, sha256=sha(p)) for p in paths]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(args):
    source, revision = build_info(args.build)
    binary = args.build / "panorama_fisheye"
    files = inputs(args)
    export = args.output / "export"
    argv = [str(binary), "--export", "--sphere-width", "3840", str(export)] + [f["path"] for f in files]
    info = dict(revision=revision, scene=args.scene, binary=sha(binary), argv=argv,
                width=3840, input=files, start=now(), stages={})
    with (args.output / "stderr.log").open("wb") as err, (args.output / "stdout.log").open("w") as log:
        start = mark = time.monotonic()
        stage = "startup"
        with sp.Popen(argv, cwd=source, stdout=sp.PIPE, stderr=err, text=True) as proc:
            for line in proc.stdout:
                t = time.monotonic()
                info["stages"][stage] = info["stages"].get(stage, 0) + t - mark
                stage, mark = line.strip(), t
                print(t - start, stage, file=log, flush=True)
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        end = time.monotonic()
        info["stages"][stage] = info["stages"].get(stage, 0) + end - mark
    info.update(finish=now(), elapsed=end - start, exit_code=proc.returncode,
                rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                output={str(f.relative_to(export)): sha(f) for f in (export / "result").glob("*")
                        if f.is_file()})
    save(args.output / "run.json", info)
    require(proc.returncode == 0, "Export failed, see stderr.log")


def png_names(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from png_names(v)
    elif isinstance(value, list):
        for v in value:
            yield from png_names(v)
    elif isinstance(value, str) and value.endswith(".png"):
        yield value


def capture(args):
    files = inputs(args)
    run = read(args.run_json)
    argv = run["argv"]
    width = run["width"]
    require(run["scene"] == args.scene and same_json(run["exit_code"], 0) and same_json(width, 3840)
            and argv[1:4] == ["--export", "--sphere-width", str(width)]
            and argv[5:] == [f["path"] for f in files]
            and [(r["path"], r["sha256"]) for r in run["input"]] ==
                [(r["path"], r["sha256"]) for r in files], "Wrong scene, inputs, command or exit code")
    out = args.output
    shutil.copyfile(args.run_json, out / "run.json")
    require(same_json(read(out / "run.json"), run), "Run changed during capture")
    shutil.copyfile(args.inputs, out / "inputs.json")
    require(read(out / "inputs.json")[args.scene] == argv[5:], "Input manifest changed")
    for i, f in enumerate(files):
        target = out / f"input-{i:02}.jpg"
        shutil.copyfile(f["path"], target)
        require(sha(target) == f["sha256"], "Input changed during capture")

    encoded = {}

    def copy(name):
        target = out / name
        shutil.copyfile(args.result / name, target)
        encoded[name] = sha(target)
        require(encoded[name] == run["output"]["result/" + name], f"Wrong run or modified {name}")
        return target

    report = read(copy("export-report.json"))
    status = read(copy("status.json"))
    selected = copy("spherical-view.txt").read_text().split()[1] + ".png"
    require(selected == report["image"] and all(
        same_json([r["width"], r["height"]], [width, width // 2]) and r["status"] for r in (report, status)),
        "Inconsistent view, sphere dimensions or decision")
    names = {p.name for p in args.result.glob("*.png")}
    required = {selected, report["coverage_mask"], report["review_mask"], "panorama.png",
                "coverage.png", "source-map.png", *png_names(report)}
    required.update(Path(p).name for p in run["output"] if p.startswith("result/") and p.endswith(".png"))
    require(required <= names, f"Missing export rasters: {required - names}")
    rasters = {}
    for name in sorted(names):
        target = copy(name)
        with target.open("rb") as stream:
            header = stream.read(26)
        channels = {2: 3, 6: 4}.get(header[25])
        require(header[:8] == b"\x89PNG\r\n\x1a\n" and header[24] == 8 and channels
                and (name not in (selected, "panorama.png") or channels == 4)
                and int.from_bytes(header[16:20], "big") == width
                and int.from_bytes(header[20:24], "big") == width // 2, f"Unexpected PNG: {name}")
        pixels = sp.check_output([args.probe, target])
        require(len(pixels) == width * (width // 2) * channels, "Incomplete raster")
        rasters[name] = dict(channels=channels, sha256=hashlib.sha256(pixels).hexdigest())
    inferred, transition = map(int, sp.check_output([args.probe, out]).split())
    require(report["inferred_mask"] == (selected[:-4] + "-inferred.png" if inferred else None)
            and report.get("observed_transition_mask") == ("observed-transition-mask.png" if transition else None),
            "Report and view masks differ")
    save(out / "capture.json", dict(scene=args.scene, inputs=[f["sha256"] for f in files],
                                    manifest_sha256=sha(out / "inputs.json"),
                                    run_sha256=sha(out / "run.json"), encoded_sha256=encoded,
                                    rasters=rasters, report=report, status=status))


def checked_capture(folder):
    run, data = read(folder / "run.json"), read(folder / "capture.json")
    require(data.get("run_sha256") == sha(folder / "run.json"), "Unbound or changed run, repeat capture")
    require(same_json(data["report"], read(folder / "export-report.json"))
            and same_json(data["status"], read(folder / "status.json"))
            and set(data["rasters"]) == {p.name for p in folder.glob("*.png")}, "Inconsistent snapshot")
    require(sha(folder / "inputs.json") == data["manifest_sha256"], "Changed archived input manifest")
    require(run["scene"] == data["scene"] and data["inputs"] == [r["sha256"] for r in run["input"]],
            "Run and capture disagree")
    for i, digest in enumerate(data["inputs"]):
        require(sha(folder / f"input-{i:02}.jpg") == digest, "Changed archived input")
    names = {*data["rasters"], "status.json", "export-report.json", "spherical-view.txt"}
    require(set(data["encoded_sha256"]) == names, "Incomplete file bindings")
    for name in names:
        require(sha(folder / name) == data["encoded_sha256"][name] == run["output"]["result/" + name],
                f"Changed archived {name}")
    return data


def compare(args):
    a, b = map(checked_capture, (args.reference, args.candidate))
    require(a["scene"] == b["scene"] and a["inputs"] == b["inputs"], "Different inputs or order")
    changed = [name for name in sorted(set(a["rasters"]) | set(b["rasters"]))
               if not same_json(a["rasters"].get(name), b["rasters"].get(name))]
    for key in ("report", "status"):
        changed.extend(f"{key}.{k}" for k in sorted(set(a[key]) | set(b[key]))
                       if k not in a[key] or k not in b[key] or not same_json(a[key][k], b[key][k]))
    print(json.dumps({"scene": a["scene"], "changed": changed}))
    return bool(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action, paths in [(inventory, "build tests"), (features, "build"), (record, "build inputs"),
                          (capture, "inputs result run-json probe"), (compare, "")]:
        sub = commands.add_parser(action.__name__)
        sub.set_defaults(action=action)
        for key in paths.split():
            sub.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
        if action in (record, capture):
            sub.add_argument("--scene", required=True)
        if action is compare:
            sub.add_argument("reference", type=Path)
            sub.add_argument("candidate", type=Path)
        else:
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action is not compare:
        args.output = args.output.resolve()
        require(not args.output.is_relative_to(Path(__file__).resolve().parents[2]),
                "Use a private directory outside the source tree")
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    return args.action(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, IndexError, sp.CalledProcessError) as error:
        sys.exit(f"Invalid or incomplete measurement: {error}")
