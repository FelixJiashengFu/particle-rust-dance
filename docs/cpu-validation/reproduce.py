"""Reproduce CPU timing, fixed-time integration and force comparisons with native binaries.

Run from a checkout of v0.25.0. Build the baseline in another checkout at
0f9a5eb. Both binaries must be release builds for the same target.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "tools/examples"
SEEDS = (42, 43, 44)
ORDER = ("old", "new", "new", "old", "new", "old", "old", "new")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(exe, *arguments):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "measurement.json"
        result = subprocess.run(
            [exe, *map(str, arguments), "--out-json", output],
            capture_output=True,
            text=True,
        )
        require(result.returncode == 0, f"{arguments}: {result.stdout}\n{result.stderr}")
        return json.loads(output.read_text(encoding="utf-8"))


def bench(exe, config, steps, backend):
    data = run(
        exe,
        "bench",
        "--config",
        config,
        "--backend",
        backend,
        "--steps",
        steps,
        "--warmup",
        40,
        "--seed",
        42,
        "--repeats",
        3,
    )
    row = data["measurements"][0]
    return row, [ms / steps for ms in row["elapsed_ms"]]


def timings(old, new, folder):
    liquid = (EXAMPLES / "neighbor-list.yml").read_text(encoding="utf-8")
    grid = folder / "grid.yml"
    grid.write_text(liquid.replace("neighborSkin: 0.4", "neighborSkin: 0"), encoding="utf-8")
    cases = [
        ("morse-100000", ROOT / "presets/10_benchmark_100k.yml", 80, "cpu"),
        ("mixture-2048", ROOT / "presets/01_morse_liquids.yml", 800, "cpu"),
        ("lj-32768", grid, 120, "cpu"),
        ("lj-list-32768", EXAMPLES / "neighbor-list.yml", 200, "cpu"),
        ("sparse-lj-32768", grid, 120, "cpu-sparse"),
        ("small-lj-216", EXAMPLES / "engine-switch.yml", 2400, "cpu"),
        ("switched-morse-216", EXAMPLES / "switched-morse.yml", 2000, "cpu"),
    ]
    results = {}
    for name, source, steps, backend in cases:
        times = {"old": [], "new": []}
        expected = None
        for key in ORDER:
            row, sample = bench({"old": old, "new": new}[key], source, steps, backend)
            digest = row["final_state_sha256"]
            if expected is None:
                expected = digest
            require(expected and digest == expected, f"state changed for {name}")
            times[key].extend(sample)
        mid = {k: statistics.median(v) for k, v in times.items()}
        results[name] = {
            "backend": backend,
            "particles": row["count"],
            "steps": steps,
            "ms_per_step": times,
            "medians": mid,
            "speedup": mid["old"] / mid["new"],
            "final_state_sha256": expected,
        }
        print(name, mid, results[name]["speedup"], flush=True)
    return results


def check(exe, cfg, backend, steps, seed, every=None):
    command = [
        "check-forces",
        cfg,
        "--backend",
        backend,
        "--steps",
        steps,
        "--seed",
        seed,
        "--sample",
        12,
        "--strict",
    ]
    if every:
        command += ["--monitor-every", every, "--reject-caps"]
    doc = run(exe, *command)
    r = doc["report"]
    require(r["outcome"] == "pass" and not doc["failures"], f"{cfg} did not pass")
    row = {
        "backend": backend,
        "steps": steps,
        "seed": seed,
        "force_rms": r["rms_force_error"],
        "max_force_error": r["max_force_error"],
        "potential_error": r["bulk"]["energy"]["absolute_error"],
        "virial_error": r["bulk"]["virial"]["absolute_error"],
        "pressure_max_error": max(x["absolute_error"] for x in r["bulk"]["pressure"]),
    }
    if every:
        m = doc["monitor"]["summary"]
        require(m["near_cap_frames"] == 0 and m["samples"] == 251, "unexpected sampling")
        row.update(
            samples=m["samples"],
            peak_energy_per_particle=m["max_energy_change_per_particle"],
            peak_momentum_per_particle=m["max_momentum_change_per_particle"],
        )
    return row


def integrations(exe, folder):
    rows = []
    for case in ("engine-switch", "switched-morse"):
        template = (EXAMPLES / f"{case}.yml").read_text(encoding="utf-8")
        template = template.replace("  minGridSize:", "  neighborSkin: 0.4\n  minGridSize:")
        require("  dT: 0.002\n" in template, "source timestep changed")
        tests = [
            ("cpu", 1, False),
            ("cpu-f64", 1, False),
            ("cpu-f64", 3, False),
            ("cpu-yoshida4", 1, False),
            ("cpu-yoshida4", 2, False),
        ]
        if case == "engine-switch":
            tests += [("cpu", 64, False), ("cpu", 64, True), ("cpu-f64", 64, False)]
        for backend, factor, compensated in tests:
            dt = 0.002 / factor
            text = template.replace("  dT: 0.002\n", f"  dT: {dt:.17g}\n")
            if compensated:
                text = text.replace("simulation:\n", "simulation:\n  compensatedDrift: true\n")
            source = folder / "accuracy.yml"
            source.write_text(text, encoding="utf-8")
            trials = []
            for seed in SEEDS:
                trial = check(exe, source, backend, 1000 * factor, seed, 4 * factor)
                trial.update(case=case, dt=dt, compensated=compensated)
                rows.append(trial)
                trials.append(trial["peak_energy_per_particle"])
            print(case, backend, factor, compensated, statistics.median(trials), flush=True)
    return rows


def costs(exe, folder):
    # Identical source, warmup and seed. More timed outer steps give the
    # faster solver a measurement interval long enough to reduce timer noise.
    template = (EXAMPLES / "engine-switch.yml").read_text(encoding="utf-8")
    source = folder / "cost.yml"
    source.write_text(
        template.replace("  minGridSize:", "  neighborSkin: 0.4\n  minGridSize:"),
        encoding="utf-8",
    )
    results = {}
    engines = ("cpu", "cpu-f64", "cpu-yoshida4")
    for current in (engines, tuple(reversed(engines)), engines, tuple(reversed(engines))):
        for name in current:
            steps = 1500 if name == "cpu-yoshida4" else 4500
            row, samples = bench(exe, source, steps, name)
            trial = results.setdefault(
                name, {"steps": steps, "ms_per_step": [], "state": row["final_state_sha256"]}
            )
            require(trial["state"] == row["final_state_sha256"], "non-reproducible timing")
            trial["ms_per_step"].extend(samples)
    for trial in results.values():
        trial["median"] = statistics.median(trial["ms_per_step"])
    return results


def electrostatics(exe, folder):
    rows = []
    source = folder / "ion.yml"
    for case in ("molten-salt", "planar-ions"):
        template = (EXAMPLES / f"{case}.yml").read_text(encoding="utf-8")
        for tolerance in ("1.0e-4", "1.0e-6", "1.0e-8"):
            text = template.replace("tolerance: 1.0e-4", f"tolerance: {tolerance}")
            source.write_text(text, encoding="utf-8")
            row = check(exe, source, "cpu-f64", 6, 42)
            row.update(case=case, tolerance=float(tolerance))
            rows.append(row)
            print(case, tolerance, row["force_rms"], flush=True)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, help="0f9a5eb binary, omit for precision alone")
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    require(args.threads > 0, "choose a positive thread count")
    require(not args.out.exists(), "choose a new output file")
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    candidate = args.candidate.resolve(strict=True)
    document = {
        "platform": platform.system(),
        "arch": platform.machine(),
        "threads": args.threads,
        "candidate": subprocess.check_output([candidate, "--version"], text=True).strip(),
        "warmup": 40,
        "repeats": 3,
        "timing_order": ORDER,
        "timing_seed": 42,
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.baseline:
            old = args.baseline.resolve(strict=True)
            document["baseline"] = subprocess.check_output([old, "--version"], text=True).strip()
            document["timing"] = timings(old, candidate, folder)
        document["cost"] = costs(candidate, folder)
        document["nve"] = integrations(candidate, folder)
        document["ewald"] = electrostatics(candidate, folder)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(document, output, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
