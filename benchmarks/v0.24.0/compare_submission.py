"""Test CUDA submission strategies on a tuning seed, separate from the comparison."""

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from run_suite import Job, sha, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=4)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    program = args.exe.resolve()
    digest = sha(program)
    conditions = [(side, b) for b in (4, 250) for side in (6, 10, 16, 20)]
    obs = defaultdict(list)
    rng = random.Random(802022)
    reverse = {cell: rng.randrange(2) for cell in conditions}
    for r in range(args.repeat):
        rng.shuffle(conditions)
        for side, batch in conditions:
            d = {}
            first = (r + reverse[side, batch]) % 2
            for flag in (first, 1 - first):
                job = Job("replay", side, batch, r + 1, "cuda", seed=1789, warm=20, steps=1000, xyz=False)
                env = dict(
                    os.environ,
                    RAYON_NUM_THREADS="8",
                    PARTICLE_DANCE_CUDA_GRAPHS=str(flag),
                    PARTICLE_DANCE_EXPECT_GPU="RTX 2080",
                )
                env.pop("PARTICLE_DANCE_CUDA_TEAM", None)
                out = root / (job.name + f"-graph{flag}.json")
                if not out.exists():
                    cmd = [
                        str(program),
                        "engine-bench",
                        "--engine",
                        "cuda",
                        "--seed",
                        "1789",
                        "--warmup",
                        "20",
                        "--steps",
                        "1000",
                        "--side",
                        str(side),
                        "--batch",
                        str(batch),
                        "--out-json",
                        str(out),
                    ]
                    subprocess.run(
                        cmd,
                        capture_output=True,
                        check=True,
                        env=env,
                        timeout=90,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                result = json.loads(out.read_text(encoding="utf8"))
                verify(job, result)
                if "cuda_dispatch" in result:
                    assert bool(result["cuda_dispatch"]["graph_steps"]) == bool(flag)
                d[flag] = result
            for k in ("initial", "final"):
                assert d[0][k] == d[1][k], (job, k, d[0][k], d[1][k])
            for a, b in zip(d[0]["batches"], d[1]["batches"], strict=True):
                assert all(a[k] == b[k] for k in ("energy", "kinetic", "virial", "potential", "step"))
            pair = {f"graph_{i}": d[i]["steps_per_second"] for i in (0, 1)}
            ratio = pair["graph_1"] / pair["graph_0"]
            obs[side, batch].append(
                dict(
                    n=side**3,
                    batch=batch,
                    rep=r + 1,
                    first=first,
                    **pair,
                    ratio=ratio,
                    initial=d[0]["initial"]["phase_sha256"],
                    final=d[0]["final"]["phase_sha256"],
                    binary_sha256=digest,
                )
            )
            print(side**3, batch, r + 1, round(ratio, 3), "identical", flush=True)
    with (root / "submission.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(iter(obs.values()))[0]))
        writer.writeheader()
        for (side, batch), rows in sorted(obs.items()):
            writer.writerows(rows)
            a, b = (statistics.median(x[f"graph_{i}"] for x in rows) for i in (0, 1))
            print("SUMMARY", side**3, batch, round(a), round(b), round(b / a, 3), flush=True)


if __name__ == "__main__":
    main()
