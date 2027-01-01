"""Check and optionally stage an engine study matching this release.

Only versions with a benchmarks/<tag> directory publish a study. Inspect the
archived data without extracting or executing the reproduction scripts.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(archive, name):
    with archive.open(name) as data:
        return list(csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig", newline="")))


def check_trial(archive, row):
    """Cross-check the published rates without running code from the archive."""
    stem = "raw/{suite}/{build}_{n}_{batch}_{engine}_{repeat}".format(**row)
    trial = json.loads(archive.read(stem + ".json"))
    memory = json.loads(archive.read(stem + ".mem.json"))
    require(
        trial["version"] == row["version"]
        and trial["engine"] == row["engine"]
        and trial["count"] == int(row["n"])
        and trial["batch"] == int(row["batch"])
        and trial["warmup"] == int(row["warmup"])
        and trial["steps"] == int(row["steps"])
        and trial["seed"] == int(row["seed"])
        and len(trial["batches"]) == int(row["frames"]),
        f"Workload differs from runs.csv: {stem}",
    )
    require(
        trial["initial"]["phase_sha256"] == row["initial_sha256"]
        and trial["final"]["phase_sha256"] == row["endpoint_sha256"]
        and trial["final"]["step"] == trial["warmup"] + trial["steps"]
        and sum(b["steps"] for b in trial["batches"]) == trial["steps"],
        f"Inconsistent endpoints: {stem}",
    )
    elapsed = sum(b["elapsed_ms"] for b in trial["batches"])
    rate = float(row["steps_s"])
    require(
        math.isfinite(rate)
        and rate > 0
        and elapsed > 0
        and math.isclose(elapsed, float(row["elapsed_ms"]))
        and math.isclose(rate, 1000 * trial["steps"] / elapsed)
        and math.isclose(rate, trial["steps_per_second"])
        and math.isclose(memory["peak_rss"] / 2**20, float(row["peak_rss_mib"])),
        f"Inconsistent time, throughput or memory: {stem}",
    )
    return rate


def check(directory, tag):
    manifest = json.loads((directory / "artifacts.json").read_text(encoding="utf-8"))
    require(manifest["tag"] == tag, "Stale study version")
    if manifest.get("protocol") == "rtx2080-v1":
        from validate_rtx_study import verify_study

        return verify_study(directory, tag, manifest)
    stem = f"Particle-Dance-{tag}-Engine-"
    files = [directory / (stem + suffix) for suffix in ("Comparison-zh-CN.pdf", "Data.zip")]
    for file in files:
        require(file.is_file() and not file.is_symlink(), f"Missing or linked asset: {file.name}")
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        require(digest == manifest["sha256"][file.name], f"Digest mismatch: {file.name}")
    with files[0].open("rb") as pdf:
        require(pdf.read(5) == b"%PDF-", "Invalid report")
    with zipfile.ZipFile(files[1]) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate entries")
        require(
            all(
                not n.startswith("/") and ".." not in n.split("/") and "\\" not in n and ":" not in n
                for n in names
            ),
            "Unsafe entry",
        )
        require(archive.testzip() is None, "Corrupt data archive")
        for name in ("run.py", "summarize.py", "worker_io.py", "kernel.py", "README.md"):
            expected = (directory / name).read_bytes().replace(b"\r\n", b"\n")
            require(archive.read(name) == expected, f"Stale copy of {name}")
        viewer = "Engine-Comparison.zh-CN.html"
        expected_html = (ROOT / "docs" / viewer).read_bytes().replace(b"\r\n", b"\n")
        require(archive.read(viewer) == expected_html, "Incorrect offline viewer")
        require(b"__MEASURED_ROWS__" not in expected_html and tag.encode() in expected_html, "Stale viewer")
        runs = read_rows(archive, "runs.csv")
        summary = read_rows(archive, "summary.csv")
        require(len(runs) == manifest["runs"] and len(summary) == manifest["groups"], "Study size mismatch")
        require(len(read_rows(archive, "accuracy.csv")) == manifest["endpoints"], "Missing endpoint data")
        fields = ("suite", "build", "n", "batch", "engine")
        groups = defaultdict(dict)
        require(
            {row["engine"] for row in runs}
            == {"native", "cpu", "cpu-sparse", "cpu-direct", "openmm", "lammps"},
            "Expected six engines",
        )
        starts = {}
        for row in runs:
            n = row["n"]
            require(
                starts.setdefault(n, row["initial_sha256"]) == row["initial_sha256"],
                "Mismatched initial phase",
            )
            if row["build"] == "current":
                require("v" + row["version"] == tag, "Stale executable")
            group = groups[tuple(row[k] for k in fields)]
            repeat = int(row["repeat"])
            require(repeat not in group, "Duplicate observation")
            group[repeat] = check_trial(archive, row)
        expected = set(range(1, manifest["repeats"] + 1))
        for row in summary:
            rates = groups.pop(tuple(row[k] for k in fields), {})
            require(set(rates) == expected, "Missing group or repeat")
            for column, aggregate in [("min_rate", min), ("max_rate", max), ("steps_s", median)]:
                require(
                    math.isclose(float(row[column]), aggregate(rates.values())),
                    f"Summary disagrees with raw observations: {column}",
                )
        require(not groups, "Missing summary rows")
    print(f"Verified {tag} study: {len(runs)} runs, {len(summary)} combinations")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    with (ROOT / "Cargo.toml").open("rb") as f:
        tag = "v" + tomllib.load(f)["workspace"]["package"]["version"]
    directory = ROOT / "benchmarks" / tag
    if not directory.is_dir():
        return
    for file in check(directory, tag):
        if args.stage:
            with file.open("rb") as source, (args.stage / file.name).open("xb") as dest:
                shutil.copyfileobj(source, dest)


if __name__ == "__main__":
    main()
