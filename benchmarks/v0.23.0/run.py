"""Run matched Studio workloads in isolated processes. No output is overwritten."""

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

import psutil

ENGINES = ("native", "cpu", "cpu-sparse", "cpu-direct", "openmm", "lammps")


def measure(exe, python, dest, engine, side, steps, batch, warmup, threads, seed, coords):
    argv = [
        str(exe),
        "engine-bench",
        "--engine",
        engine,
        "--side",
        str(side),
        "--batch",
        str(batch),
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
        "--seed",
        str(seed),
        "--out-json",
        str(dest),
    ]
    if coords:
        argv += ["--coordinates"]
    if engine in ENGINES[4:]:
        if not python:
            raise ValueError("An absolute --python path is required for external providers")
        argv += ["--python", str(python)]
    env = dict(
        os.environ,
        RAYON_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    start = time.perf_counter()
    peak = 0
    peak_host = 0
    peak_worker = 0
    samples = 0
    with dest.with_suffix(".log").open("xb") as log:
        child = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        proc = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                host = proc.memory_info().rss
                worker = sum(p.memory_info().rss for p in proc.children(recursive=True))
                peak = max(peak, host + worker)
                peak_worker = max(peak_worker, worker)
                peak_host = max(peak_host, host)
                samples += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if time.perf_counter() - start > 450:
                child.kill()
                child.wait()
                raise TimeoutError(str(dest))
            time.sleep(0.025)
    if child.returncode:
        raise RuntimeError(dest.with_suffix(".log").read_text("utf8", errors="replace")[-900:])
    wall_ms = (time.perf_counter() - start) * 1e3
    data = json.loads(dest.read_text("utf8"))
    assert data["count"] == side**3 and data["engine"] == engine and data["seed"] == seed
    assert data["final"]["step"] == steps + warmup and sum(v["steps"] for v in data["batches"]) == steps
    assert data["elapsed_ms"] > 0 and data["threads"] == threads
    memory = {
        "peak_rss": peak,
        "peak_worker_rss": peak_worker,
        "peak_host_rss": peak_host,
        "samples": samples,
        "wall_ms": wall_ms,
    }
    with dest.with_suffix(".mem.json").open("x", encoding="utf8") as f:
        json.dump(memory, f)
    batches = [v["elapsed_ms"] for v in data["batches"]]
    print(
        dest.stem,
        f"{data['steps_per_second']:.1f} step/s, P50 {statistics.median(batches):.3f} ms, "
        f"activate {data['activation_ms']:.1f} ms, RSS {peak / 2**20:.1f} MiB",
        data["initial"]["phase_sha256"][:8],
        data["final"]["phase_sha256"][:8],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--before", type=Path)
    p.add_argument("--python", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sides", type=int, nargs="+", default=[6, 10, 16])
    p.add_argument("--batches", type=int, nargs="+", default=[4])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    p.add_argument("--no-coordinates", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    binaries = {"current": args.exe.resolve()}
    if args.before:
        binaries["before"] = args.before.resolve()
    digests = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in binaries.items()}
    (root / "executables.json").write_text(json.dumps(digests, indent=2), encoding="utf8")
    interpreter = args.python.absolute() if args.python else None
    rng = random.Random(1709)
    for rep in range(1, args.repeats + 1):
        cases = [(n, b, e) for n in args.sides for b in args.batches for e in args.engines]
        rng.shuffle(cases)
        for idx, (side, batch, engine) in enumerate(cases):
            keys = list(binaries)
            if (idx + rep) % 2:
                keys.reverse()
            for key in keys:
                name = f"{key}_{side**3}_{batch}_{engine}_{rep}.json"
                measure(
                    binaries[key],
                    interpreter,
                    root / name,
                    engine,
                    side,
                    args.steps,
                    batch,
                    args.warmup,
                    args.threads,
                    args.seed,
                    not args.no_coordinates and rep == 1,
                )


if __name__ == "__main__":
    main()
