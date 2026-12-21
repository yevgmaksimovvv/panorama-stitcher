"""Проверка электронного справочника и его связи с индивидуальными отчётами."""

import io
import csv
import json
import sys
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict
import bisect


def audit(q, g):
    v, e, labels, warn = g
    issues = []
    if v[0][-2] != ["Начало"] or v[-1][-2] != ["Конец"] or v[0][1] != v[-1][1]:
        issues.append("terminal")
    ys = [c[2] for c in v]
    if ys != sorted(ys):
        issues.append("order")
    enters = Counter()
    for seg in e:
        for (x, y), (xx, yy) in zip(seg, seg[1:]):
            if y == yy:
                a, b = sorted((x, xx))
                j = bisect.bisect_right(ys, y) - 1
                if j >= 0:
                    k, bx, by, bw, bh = v[j][:5]
                    if by < y < by + bh and b > bx - bw / 2 and a < bx + bw / 2:
                        issues.append("hblock")
            elif x == xx:
                a, b = sorted((y, yy))
                j = bisect.bisect_left(ys, a)
                m = bisect.bisect_left(ys, b)
                if m < len(ys) and ys[m] == b and v[m][1] == x and yy == b:
                    enters[m] += 1
                for z in v[max(0, j - 1) : m]:
                    k, bx, by, bw, bh = z[:5]
                    if a < by + bh and bx - bw / 2 < x < bx + bw / 2:
                        issues.append("vblock")
            else:
                issues.append("diagonal")
    for j in range(1, len(v)):
        if enters[j] != 1:
            issues.append("in" + str(enters[j]))
    return issues


def check(g):
    nodes, lines, labels, w = g
    ports = set()
    for k, x, y, ww, h, *_ in nodes:
        ports.update([(x, y), (x, y + h)])
        if k == "d":
            ports.update([(x - ww // 2, y + h // 2), (x + ww // 2, y + h // 2)])
    con = Counter()
    vx = defaultdict(list)
    hy = defaultdict(list)
    issues = []
    for pts in lines:
        for (x, y), (a, b) in zip(pts, pts[1:]):
            con[(x, y)] += 1
            con[(a, b)] += 1
            if x == a:
                vx[x].append((min(y, b), max(y, b)))
            else:
                hy[y].append((min(x, a), max(x, a)))
    for pt, n in con.items():
        if n != 1 or pt in ports:
            continue
        x, y = pt
        if not any(a < x < b for a, b in hy[y]) and not any(
            a < y < b for a, b in vx[x]
        ):
            issues.append(("dangle", pt))
    for k, mp in [("vdup", vx), ("hdup", hy)]:
        for p, items in mp.items():
            it = sorted(items)
            for (a, b), (c, d) in zip(it, it[1:]):
                if b > c:
                    issues.append((k, (p, c, min(b, d))))
    return issues


def verify_graph(q):
    nodes, edges, labels, warnings = q["graph"]
    assert q["flow"] and nodes and len(nodes) == q["nblocks"]
    assert not warnings and not q["warn"], q["id"]
    assert len([n for n in nodes if n[0] == "t"]) == 2
    assert (nodes[0][1], nodes[0][3:5]) == (nodes[-1][1], nodes[-1][3:5])
    assert nodes[-1][2] > max(n[2] + n[4] for n in nodes[:-1])
    assert not audit(q, q["graph"]), q["id"]
    assert not check(q["graph"]), q["id"]
    assert len(labels) >= 2 * sum(n[0] == "d" for n in nodes), q["id"]
    assert not any(line < q["a"] or line > q["z"] for *_, line in nodes if line), q[
        "id"
    ]


def verify_files(data, repo):
    for ver in ("140c5fd", "4445d84"):
        cmd = [
            "git",
            "-C",
            str(repo),
            "ls-tree",
            "-r",
            ver,
            "--",
            "src",
            "include",
            "viewer",
            "experiments",
            "tests",
        ]
        blobs = {
            s.split("\t")[1]: s.split()[2]
            for s in subprocess.check_output(cmd).decode().splitlines()
            if s.endswith(
                (
                    ".cpp",
                    ".h",
                    ".hpp",
                    ".inc",
                    ".js",
                    ".mjs",
                    ".py",
                    ".cc",
                    ".c",
                    ".cxx",
                    ".hh",
                )
            )
        }
        items = [f for f in data["files"] if f["v"] == ver]
        assert set(blobs) == {f["f"] for f in items}
        result = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            input="".join(blobs[f["f"]] + "\n" for f in items).encode(),
            capture_output=True,
            check=True,
        )
        stream = io.BytesIO(result.stdout)
        for f in items:
            sha, kind, size = stream.readline().split()
            raw = stream.read(int(size))
            assert (
                stream.read(1) == b"\n"
                and sha.decode() == blobs[f["f"]]
                and kind == b"blob"
            )
            assert raw.decode(errors="replace").splitlines() == f["src"], f["f"]
        print(ver, "Сверено файлов с Git", len(items))


def main():
    if not __debug__:
        raise RuntimeError("Для проверки запустите Python без параметра -O.")
    directory = Path(__file__).resolve().parent
    html = (directory / "Функции.html").read_text(encoding="utf-8")
    payload = html.split('<script type="application/json" id="payload">', 1)[1].split(
        "</script>", 1
    )[0]
    data = json.loads(payload)
    files = data["files"]
    for f in files:
        if "alias" in f:
            f["src"] = files[f["alias"]]["src"]
    if len(sys.argv) > 1:
        verify_files(data, Path(sys.argv[1]))
    defs = {q["id"]: q for q in data["defs"]}
    assert len(defs) == len(data["defs"]) == 8946
    notes = Counter()
    counts = Counter()
    for uid, q in defs.items():
        verify_graph(q)
        variants = [[q["file"], q["a"], q["z"]]]
        if "also" in q:
            variants.append(q["also"])
        for x, a, z in variants:
            assert 0 < a <= z <= len(files[x]["src"]) and z - a == q["z"] - q["a"]
            counts[files[x]["v"]] += 1
        if q.get("note"):
            assert all(q["note"][k] for k in ("input", "output", "purpose", "logic"))
            notes[q["cat"]] += 1
            svg = ET.parse(directory / "Схемы" / (uid + ".svg"))
            labels = [t.text for t in svg.iter("{http://www.w3.org/2000/svg}text")]
            assert labels.count("Начало") == labels.count("Конец") == 1
            assert (
                len(
                    [
                        s
                        for s in svg.iter("{http://www.w3.org/2000/svg}polyline")
                        if s.get("fill")
                    ]
                )
                == q["nblocks"] - 1
            )
    assert [notes[j] for j in range(1, 7)] == [54, 95, 50, 59, 50, 71]
    assert counts == {"140c5fd": 7422, "4445d84": 8638}
    with (directory / "Указатель.csv").open(encoding="utf-8-sig", newline="") as src:
        items = list(csv.reader(src, delimiter=";"))[1:]
        assert [i[0] for i in items] == list(defs)
    for i in range(1, 7):
        (doc,) = list((directory / "DOCX").glob(f"0{i}_*.docx"))
        with zipfile.ZipFile(doc) as z:
            text = "".join(ET.fromstring(z.read("word/document.xml")).itertext())
        for q in defs.values():
            if q.get("note") and q["cat"] == i:
                assert q["id"] in text and q["n"] in text, q["id"]
    print("Схем функций", len(defs))
    print("Блоков", sum(q["nblocks"] for q in defs.values()))
    print("Подробных описаний и отдельных SVG", sum(notes.values()))
    print(
        "Проверены соединения и ссылки. Семантика алгоритмов требует сверки с исходным кодом."
    )


if __name__ == "__main__":
    main()
