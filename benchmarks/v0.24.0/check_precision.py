"""Reproduce the periodic-pair sensitivity table with the shipped worker."""

import json
import os
import runpy
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
TESTS = BASE / "worker_test.py"
if not TESTS.is_file():
    TESTS = BASE / "../../crates/hive-app/src/studio/engines/worker_test.py"


def main():
    if not __debug__:
        raise RuntimeError("Use normal Python assertions")
    test = runpy.run_path(str(TESTS))
    request = test["REQUEST"]
    cases = [
        ("table-unrounded", request),
        (
            "table-Studio",
            dict(request, pairs=np.asarray(request["pairs"], dtype=np.float32).astype(float).tolist()),
        ),
        ("one", dict(request, masses=[1.0], pairs=request["pairs"][:1], types=[0, 0, 0])),
    ]
    os.environ["PARTICLE_DANCE_EXPECT_GPU"] = "RTX 2080"
    report = []
    for label, model in cases:
        os.environ["PARTICLE_DANCE_OPENMM_PLATFORM"] = "Reference"
        reference = test["run"]("openmm", model)
        os.environ["PARTICLE_DANCE_OPENMM_PLATFORM"] = "CUDA"
        for precision in ("mixed", "double"):
            os.environ["PARTICLE_DANCE_OPENMM_PRECISION"] = precision
            frames = test["run"]("openmm", model)
            assert [x["step"] for x in frames] == [0, 1, 15]
            assert f"CUDA 0 / {precision}" in frames[0]["provider"]
            result = {}
            for key in ("positions", "velocities", "forces", "energy"):
                v = np.array([x[key] for x in frames])
                ref = np.array([x[key] for x in reference])
                result[key] = float(np.max(np.abs(v - ref)))
            report.append(
                dict(model=label, precision=precision, observed=result, provider=frames[0]["provider"])
            )
            print(label, precision, result)
    with Path("proof-table.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
