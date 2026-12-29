"""Inspect provider payload size and encoding time on a deterministic synthetic lattice."""

import argparse
import io
import json
import runpy
import statistics
import time
from pathlib import Path

import numpy as np

args = argparse.ArgumentParser(description=__doc__)
args.add_argument(
    "--worker", type=Path, required=True, help="Trusted local worker.py from a checked-out source revision"
)
worker = runpy.run_path(str(args.parse_args().worker))
for side in [6, 10, 16]:
    n = side**3
    box = float(np.float32(7.6 * side / 6))
    v = np.random.default_rng(42).normal(0, 0.5, size=(n, 3))
    v -= v.mean(axis=0)
    pts = (np.indices((side,) * 3).reshape(3, n).T + 0.5) * box / side
    template = dict(
        masses=[1.0],
        pairs=[[1.0, 1.0, 2.5]],
        box=[box] * 3,
        positions=pts.tolist(),
        velocities=v.tolist(),
        types=[0] * n,
        dt=float(np.float32(0.002)),
    )
    for name in ("Lammps", "OpenMM"):
        m = worker[name](template)
        m.advance(0)
        group = []
        for rep in range(28):
            t = time.perf_counter_ns()
            x = m.advance(4)
            elapsed = time.perf_counter_ns()
            x.update(step=(rep + 1) * 4, provider=m.provider)
            if "write_frame" in worker:
                fp = io.BytesIO()
                worker["write_frame"](fp, x)
                payload = fp.getvalue()
            else:
                payload = json.dumps(x, allow_nan=False, separators=(",", ":")).encode("utf8")
            end = time.perf_counter_ns()
            group.append(((elapsed - t) * 1e-6, (end - elapsed) * 1e-6, len(payload)))
        step, encode, length = [statistics.median(col) for col in zip(*group[4:])]
        print(
            n,
            name,
            "%.3f compute/gather, %.3f encode ms (%.1f%%), %d bytes/frame"
            % (step, encode, 100 * encode / (encode + step), length),
            flush=True,
        )
        if hasattr(m, "sim"):
            m.sim.close()
        del m
