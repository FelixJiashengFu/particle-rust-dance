"""Same warm state on every repeat of the existing native bench command."""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path
from statistics import median


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path, required=True)
    cli.add_argument("--exe", type=Path, required=True)
    cli.add_argument(
        "--source", type=Path, required=True, help="Source checkout or extracted release directory"
    )
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    demo = (a.source / "tools/examples/engine-switch.yml").read_text("utf-8")
    dilute = a.out / "dilute.yml"
    text = (
        demo.replace("216 particles", "8000 particles")
        .replace("count: 216", "count: 8000")
        .replace("7.6", "150.0")
    )
    assert "count: 8000" in text and text.count("150.0") == 3
    dilute.write_text(text, encoding="utf-8")
    cases = {
        "morse": (a.source / "presets/01_morse_liquids.yml", 320),
        "big": (a.source / "presets/10_benchmark_100k.yml", 64),
        "dilute": (dilute, 160),
    }
    tasks = [(case, engine) for case in cases for engine in ["gpu", "cpu", "cpu-sparse"]]
    random.Random(811).shuffle(tasks)
    binaries = {"before": a.before.resolve(), "current": a.exe.resolve()}
    samples = {}
    for idx, (case, engine) in enumerate(tasks):
        cfg, steps = cases[case]
        checks = set()
        ordered = list(binaries)
        if idx % 2:
            ordered.reverse()
        for label in ordered:
            dest = a.out / (case + "_" + engine + "_" + label + ".json")
            args = [
                str(binaries[label]),
                "bench",
                "--backend",
                engine,
                "--config",
                str(cfg),
                "--warmup",
                "8",
                "--steps",
                str(steps),
                "--repeats",
                "5",
                "--seed",
                "42",
                "--out-json",
                str(dest),
            ]
            p = subprocess.run(
                args, capture_output=True, timeout=280, env=dict(os.environ, RAYON_NUM_THREADS="8")
            )
            if p.returncode:
                raise RuntimeError((p.stdout + p.stderr).decode("utf-8", "replace")[-1000:])
            data = json.loads(dest.read_text("utf-8"))
            result = data["measurements"][0]
            checks.add(result["final_state_sha256"])
            assert len(result["elapsed_ms"]) == 5 and result["count"] in {2048, 8000, 100000}
            samples[case, engine, label] = median(result["elapsed_ms"]) / steps
            print(
                case,
                engine,
                label,
                result["count"],
                round(samples[case, engine, label], 6),
                result["final_state_sha256"][:12],
                flush=True,
            )
        print("same stored state", len(checks) == 1, flush=True)


if __name__ == "__main__":
    run()
