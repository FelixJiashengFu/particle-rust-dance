"""Validate the four-way study without running any archived code or loading a driver."""

import csv
import hashlib
import io
import json
import math
import re
import struct
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
GPU = "NVIDIA GeForce RTX 2080"
ENGINES = ("wgpu", "cuda", "openmm", "lammps")
SIZES = (216, 1000, 4096, 8000)
SOURCES = (
    "README.md",
    "run_suite.py",
    "telemetry.py",
    "summarize.py",
    "force_proof.py",
    "cuda_smoke.py",
    "trace_kokkos.cpp",
    "build_lammps.sh",
    "stage_runtime.sh",
    "setup.sh",
    "bridge.py",
    "run-kk.sh",
    "compare_submission.py",
    "check_precision.py",
)
VIEW = "RTX2080-Comparison.zh-CN.html"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(z, name):
    with z.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))


def matrix():
    for n in SIZES:
        for b in (4, 250, 1000) + ((1, 16, 64) if n == 1000 else ()):
            for mode in ENGINES:
                yield ("main", n, b, mode), (8, 20, 1000)
    for n in SIZES[:3]:
        for mode in ("ommref", "lmpcpu", "ommdouble", "lmpdouble"):
            yield ("control", n, 4, mode), (4, 20, 1000)
        for mode in ENGINES:
            yield ("long", n, 100, mode), (3, 0, 50000)
    for n in (1000, 4096):
        for mode in ENGINES:
            yield ("memory", n, 4, mode), (4, 20, 4000)
    yield ("reference", 8000, 4, "ommref"), (1, 20, 1000)


def key(r):
    return (r["suite"], int(r["n"]), int(r["batch"]), r["mode"])


def provider(d, mode):
    p = d["provider"]
    if mode == "ommref":
        return d["engine"] == "openmm" and p.endswith(" / Reference")
    if mode == "lmpcpu":
        return d["engine"] == "lammps" and p.endswith("/ lj/smooth/linear + nve")
    if mode == "wgpu":
        return d["engine"] == "native" and p == GPU
    if GPU not in p or "CUDA 0" not in p:
        return False
    if mode == "cuda":
        launch = d["cuda_dispatch"]
        team = 16 if d["count"] <= 1024 else (8 if d["count"] <= 4096 else 4)
        return (
            d["engine"] == "cuda"
            and p.startswith("Particle/Dance CUDA 0")
            and "sm_75" in p
            and launch["threads_per_particle"] == team
            and 0 <= launch["graph_steps"] <= d["batch"]
        )
    if ("double" if mode.endswith("double") else "mixed") not in p:
        return False
    if mode in ("lammps", "lmpdouble"):
        return d["engine"] == "lammps" and all(
            v in p
            for v in ("LAMMPS 20260930", "lj/smooth/linear/kk/device", "nve/kk/device", "Kokkos CUDA 0")
        )
    return d["engine"] == "openmm" and p.startswith("OpenMM 8.6.1 / CUDA 0")


def endpoint(e, n, coords):
    require(("particles" in e) == coords and math.isfinite(e["energy"]), "Incorrect snapshot")
    h = e["phase_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", h), "Invalid state checksum")
    if coords:
        data = hashlib.sha256()
        require(len(e["particles"]) == n, "Incomplete snapshot")
        for i, p in enumerate(e["particles"]):
            xyzv = (*p["xyz"], *p["velocity"])
            require(i == p["id"] and all(map(math.isfinite, xyzv)), "Invalid particle")
            data.update(struct.pack("<I6f", i, *xyzv))
        require(data.hexdigest() == h, "State checksum mismatch")
    return h


def check_trial(z, tag, plan, row, settings, starts):
    suite, n, batch, mode = key(row)
    runs, warm, steps = settings
    rep = int(row["repeat"])
    require(1 <= rep <= runs, "Unexpected repeat")
    seed = (42, 137, 9001)[rep - 1] if suite == "long" else 42
    xyz = (rep == 1 or suite == "long") and suite != "memory"
    stem = f"{suite}-{n:04}-b{batch:04}-s{seed}-r{rep:02}-{mode}"
    base = f"raw/{suite}/{stem}"
    raw = z.read(base + ".json")
    d = json.loads(raw)
    monitor = json.loads(z.read(base + ".measurement.json"))
    entry = plan["jobs"][int(row["seq"]) - 1]
    require(
        monitor["job"] == entry
        and monitor["json_sha256"] == digest(raw)
        and entry
        == dict(
            suite=suite,
            side=d["side"],
            batch=batch,
            trial=rep,
            mode=mode,
            seed=seed,
            warm=warm,
            steps=steps,
            xyz=xyz,
        )
        and row["trial"] == stem
        and row["provider"] == d["provider"]
        and row["binary_sha256"] == plan["binary_sha256"],
        f"Plan, sample or trial mismatch in {stem}",
    )
    require(
        "v" + d["version"] == tag
        and d["schema"] == "particle-dance.engine-bench.v1"
        and provider(d, mode)
        and d["adapter"] == GPU == row["adapter"]
        and d["adapter_type"] == "DiscreteGpu"
        and d["adapter_backend"] == row["backend"]
        and d["threads"] == 8
        and d["seed"] == seed == int(row["seed"])
        and d["side"] ** 3 == d["count"] == n
        and d["batch"] == batch
        and d["steps"] == steps == int(row["steps"])
        and d["warmup"] == warm == int(row["warm"])
        and abs(d["dt"] - 0.002) < 1e-8
        and abs(d["box_edge"] - 7.6 * d["side"] / 6) < 3e-6,
        f"Inconsistent model or device in {stem}",
    )
    phase = endpoint(d["initial"], n, xyz)
    require(
        d["initial"]["step"] == 0
        and d["final"]["step"] == warm + steps
        and math.isclose(d["final"]["time"], (steps + warm) * 0.002, rel_tol=1e-6)
        and phase == starts.setdefault((n, seed), phase) == row["initial_sha256"]
        and endpoint(d["final"], n, xyz) == row["final_sha256"],
        f"Initial or final state mismatch in {stem}",
    )
    frames = d["batches"]
    require(len(frames) == math.ceil(steps / batch) == int(row["frames"]), f"Missing batch in {stem}")
    elapsed = []
    for j, f in enumerate(frames):
        require(
            f["steps"] == min(batch, steps - batch * j)
            and f["step"] == warm + min(steps, batch * (j + 1))
            and 0 <= f["submit_ms"] <= f["elapsed_ms"]
            and math.isfinite(f["energy"])
            and math.isfinite(f["virial"])
            and math.isclose(f["kinetic"] + f["potential"], f["energy"], abs_tol=1e-9),
            f"Incorrect step or energy in {stem}",
        )
        elapsed.append(f["elapsed_ms"])
    total = sum(elapsed)
    rate = steps * 1000 / total
    require(
        0 < rate < math.inf
        and math.isclose(rate, d["steps_per_second"])
        and math.isclose(total, d["elapsed_ms"])
        and math.isclose(total, float(row["elapsed_ms"]))
        and math.isclose(rate, float(row["steps_s"]))
        and math.isclose(median(elapsed), float(row["frame_p50"]))
        and math.isclose(sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1], float(row["frame_p95"]))
        and math.isclose(monitor["wall_ms"], float(row["wall_ms"])),
        f"Rate or latency mismatch in {stem}",
    )
    if suite == "memory":
        count = sum(
            d["timed_start_unix_us"] <= sample["us"] <= d["timed_end_unix_us"]
            for sample in monitor["telemetry"]
        )
        require(count >= 2, f"No timed GPU samples in {stem}")
    return rate


def check_tables(z, tag, manifest):
    expected = dict(matrix())
    plans = {}
    for suite in sorted({k[0] for k in expected}):
        plan = json.loads(z.read(f"raw/{suite}/plan.json"))
        require(
            plan["suite"] == suite
            and plan["card"] == GPU
            and plan["driver"] == "621.47"
            and len(plan["jobs"]) == sum(v[0] for k, v in expected.items() if k[0] == suite)
            and plan["binary_sha256"] == manifest["binary_sha256"],
            "Inconsistent device or schedule",
        )
        plans[suite] = plan
    runs = records(z, "runs.csv")
    summary = records(z, "summary.csv")
    require(
        len(runs) == 597 == manifest["runs"] and len(summary) == len(expected) == manifest["groups"],
        "Incomplete matrix",
    )
    observed = defaultdict(dict)
    starts = {}
    for row in runs:
        group = key(row)
        rep = int(row["repeat"])
        require(group in expected and rep not in observed[group], "Unknown or duplicate trial")
        observed[group][rep] = check_trial(z, tag, plans[group[0]], row, expected[group], starts)
    for row in summary:
        group = key(row)
        values = observed.pop(group).values()
        require(len(values) == expected[group][0] == int(row["runs"]), "Missing repeats")
        for column, function in [("minimum", min), ("maximum", max), ("steps_s", median)]:
            require(math.isclose(function(values), float(row[column])), f"Wrong {column} in {group}")
    require(not observed, "Missing summaries")
    for table, count in [
        ("comparisons", 75),
        ("accuracy", 29),
        ("resources", 8),
        ("long", 36),
        ("rdf", 2520),
    ]:
        require(len(records(z, table + ".csv")) == count, f"Missing {table} rows")


def check_archive(z, directory):
    names = z.namelist()
    require(len(names) == len(set(names)), "Duplicate archive member")
    require(
        all(
            re.fullmatch(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*", n)
            and ".." not in n.split("/")
            and "." not in n.split("/")
            for n in names
        ),
        "Unexpected archive path",
    )
    require(sum(f.file_size for f in z.infolist()) < 1_500_000_000, "Excessive study size")
    require(
        all((m.external_attr >> 16) & 0o170000 != 0o120000 for m in z.infolist()), "Linked archive member"
    )
    checksums = {}
    for line in z.read("SHA256SUMS.txt").decode("ascii").splitlines():
        sha, member = line.split("  ", 1)
        require(member not in checksums, "Duplicate digest")
        checksums[member] = sha
    require(set(checksums) == set(names) - {"SHA256SUMS.txt"}, "Unexpected or missing member")
    for name, expected in checksums.items():
        require(digest(z.read(name)) == expected, f"Stale {name}")
    require(len(records(z, "resource-runs.csv")) == 32, "Incomplete telemetry")
    require(len(records(z, "sensitivity.csv")) == 60, "Incomplete sensitivity analysis")
    for name in SOURCES:
        require(z.read(name) == (directory / name).read_bytes().replace(b"\r\n", b"\n"), f"Stale {name}")
    for name, source in [
        (VIEW, ROOT / "docs" / VIEW),
        ("worker.py", ROOT / "crates/hive-app/src/studio/engines/worker.py"),
        ("worker_test.py", ROOT / "crates/hive-app/src/studio/engines/worker_test.py"),
        ("engine-switch.yml", ROOT / "tools/examples/engine-switch.yml"),
        ("LICENSE", ROOT / "LICENSE"),
    ]:
        require(z.read(name) == source.read_bytes().replace(b"\r\n", b"\n"), f"Different {name}")
    require(b"__MEASURED_ROWS__" not in z.read(VIEW), "Empty viewer")
    kernels = ROOT / "crates/hive-app/src/studio/engines/cuda/studio.ptx.gz"
    require(z.read("studio.ptx.gz") == kernels.read_bytes(), "Different CUDA module")
    machine = json.loads(z.read("evidence/hardware.json"))
    require(
        machine["same_physical_gpu_uuid"] is True and machine["gpu"] == GPU == machine["wsl_gpu"],
        "Host and WSL identity check missing",
    )
    for mode in ("mixed", "double"):
        trace = z.read(f"evidence/trace-{mode}.tsv").decode()
        rows = list(csv.DictReader(io.StringIO(trace), delimiter="\t"))
        kernels = [r for r in rows if "PairLJSmoothLinearKokkos<" in r["name"] or "FixNVEKokkos" in r["name"]]
        require(
            sum("PairLJSmoothLinearKokkos<" in r["name"] for r in kernels) == 101
            and sum("FixNVEKokkosFusedIntegrate" in r["name"] for r in kernels) == 97
            and all((r["space"], r["device"]) == ("2", "0") and "Kokkos::Cuda" in r["name"] for r in kernels),
            f"Missing Kokkos CUDA trace for {mode}",
        )
    switches = records(z, "evidence/switch-times.csv")
    require(
        [(int(r["n"]), int(r["cycle"]), int(r["step"])) for r in switches]
        == [(n, i, 20 + 8 * (i + 1)) for n in SIZES for i in range(13)],
        "Incomplete switch measurements",
    )
    require(
        len(records(z, "evidence/presets.csv")) == 28 and len(records(z, "evidence/special.csv")) == 9,
        "Missing regression coverage",
    )


def check_viewer(z, manifest):
    """Read only the data block, never execute code from the offline page."""
    source = z.read(VIEW).decode()
    block = source.split('<script type="application/json" id="source">', 1)[1].split("</script>", 1)[0]
    data = json.loads(block)
    require(
        data["binary"] == manifest["binary_sha256"] and data["backend"] == "Vulkan",
        "Viewer source mismatch",
    )
    require(len(data["curves"]) == 36 and len(data["primary"]) == 480, "Missing viewer data")
    tables = {
        "groups": records(z, "summary.csv"),
        "primary": [r for r in records(z, "runs.csv") if r["suite"] == "main"],
        "cmp": records(z, "comparisons.csv"),
        "resources": records(z, "resources.csv"),
        "sensitivity": records(z, "sensitivity.csv"),
        "accuracy": records(z, "accuracy.csv"),
        "switch": records(z, "evidence/switch-times.csv"),
    }
    for key_name, table in tables.items():
        for point, original in zip(data[key_name], table, strict=True):
            require("mode" in point or key_name in ("cmp", "switch"), "Empty observation")
            for field, value in point.items():
                expected = original[field]
                matches = value == expected if isinstance(value, str) else value == float(expected)
                require(matches, f"Wrong viewer value in {key_name}, column {field}")


def verify_study(directory, tag, manifest):
    files = [
        directory / f"Particle-Dance-{tag}-RTX2080-{suffix}"
        for suffix in ("Comparison-zh-CN.pdf", "Data.zip")
    ]
    for path in files:
        require(path.is_file() and not path.is_symlink(), "Expected a regular file")
        with path.open("rb") as fp:
            require(
                hashlib.file_digest(fp, "sha256").hexdigest() == manifest["sha256"][path.name],
                f"Digest mismatch for {path.name}",
            )
    with files[0].open("rb") as pdf:
        require(pdf.read(5) == b"%PDF-", "Invalid report")
    with zipfile.ZipFile(files[1]) as archive:
        check_archive(archive, directory)
        check_tables(archive, tag, manifest)
        check_viewer(archive, manifest)
    print(f"Verified {tag} RTX 2080 study: 597 trials including all 480 primary runs.")
    return files
