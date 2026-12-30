"""Independent checks of the provider forces and completed timesteps. Does not time them."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORKER = next(
    (
        p
        for p in (
            ROOT / "worker.py",
            ROOT / "../../crates/hive-app/src/studio/engines/worker.py",
            ROOT / "app/crates/hive-app/src/studio/engines/worker.py",
        )
        if p.is_file()
    ),
    None,
)
RAW = Path(os.getenv("PD_RAW", ROOT / "raw"))


def case(n):
    ref = json.loads((RAW / "main" / f"main-{n:04}-b0004-s42-r01-wgpu.json").read_text())
    atoms = ref["initial"]["particles"]
    return dict(
        positions=np.array([q["xyz"] for q in atoms], np.float32).astype(float).tolist(),
        velocities=np.array([q["velocity"] for q in atoms], np.float32).astype(float).tolist(),
        types=[0] * n,
        masses=[1.0],
        pairs=[[1.0, 1.0, 2.5]],
        box=[float(np.float32(ref["box_edge"]))] * 3,
        dt=float(np.float32(0.002)),
    )


def read(a):
    response = []
    buf = io.BytesIO(a)
    while s := buf.readline():
        row = json.loads(s.decode("utf8"))
        if "error" in row:
            raise RuntimeError(row)
        for k, t in [("positions", "<f8"), ("velocities", "<f4"), ("forces", "<f4")]:
            row[k] = (
                np.frombuffer(buf.read(3 * row["count"] * np.dtype(t).itemsize), dtype=t)
                .astype(float)
                .reshape(-1, 3)
            )
        response.append(row)
    return response


def frames(data, engine, mode):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PARTICLE_DANCE_OPENMM_PLATFORM="Reference" if mode == "reference" else "CUDA",
        PARTICLE_DANCE_OPENMM_PRECISION=mode,
        PARTICLE_DANCE_EXPECT_GPU="RTX 2080",
    )
    if engine == "lammps":
        cwd = env.get("PARTICLE_DANCE_LAMMPS_WSL", "home")
        entry = "./run-kk.sh"
        if cwd == "home":
            cwd = "~"
            entry = ".local/share/particle-dance/lammps-kk-20260930/run-kk.sh"
        cmd = ["wsl.exe", "-d", "Ubuntu", "--cd", cwd, "--exec", "/bin/bash", entry, mode, "--binary-v1"]
    else:
        assert WORKER, "Missing Studio worker.py"
        cmd = [sys.executable, "-I", "-u", "-B", str(WORKER), "--binary-v1"]
    payload = (json.dumps(dict(data, engine=engine)) + "\n1\n19\n80\n").encode()
    p = subprocess.run(
        cmd,
        input=payload,
        capture_output=True,
        timeout=120,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if p.returncode:
        raise RuntimeError((p.returncode, p.stdout[-680:], p.stderr[-1000:]))
    rows = read(p.stdout)
    assert [q["step"] for q in rows] == [0, 1, 20, 100]
    if mode not in ("reference", "cpu"):
        assert "RTX 2080" in rows[0]["provider"] and "CUDA" in rows[0]["provider"]
        assert mode in rows[0]["provider"]
    return rows


def force(x, edge):
    f = np.zeros_like(x)
    total = 0.0
    rc = 2.5
    c = rc**-6
    e0 = 4 * c * (c - 1)
    slope = 24 * c * (2 * c - 1) / rc
    for i in range(0, len(x), 100):
        d = x[i : i + 100, None, :] - x[None, :, :]
        d -= edge * np.rint(d / edge)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        a, b = np.nonzero((r2 > 1e-10) & (r2 < rc**2))
        r = np.sqrt(r2[a, b])
        u = r**-6
        mag = 24 * u * (2 * u - 1) / r - slope
        total += np.sum(4 * u * (u - 1) - e0 + slope * (r - rc)) * 0.5
        np.add.at(f, i + a, (mag / r)[:, None] * d[a, b])
    return f, total


if __name__ == "__main__":
    provider = sys.argv[1]
    mode = sys.argv[2]
    outfile = Path(f"proof-{provider}-{mode}.json")
    if outfile.exists():
        raise FileExistsError(outfile)
    output = []
    for n in (216, 1000):
        init = case(n)
        response = frames(init, provider, mode)
        for step in response:
            f, e = force(step["positions"], init["box"][0])
            err = step["forces"] - f
            eper = abs(step["energy"] - e) / n
            peak = float(np.max(np.abs(err)))
            row = dict(
                n=n,
                provider=step["provider"],
                step=step["step"],
                force_abs_peak=peak,
                force_rms=float(np.sqrt(np.mean(err**2))),
                potential_delta_per_atom=eper,
            )
            print(n, step["step"], step["provider"], f"peak={peak:.6g} PE/N={eper:.6g}", flush=True)
            assert np.isfinite(err).all() and peak < 0.003 and eper < 0.0001
            if not step["step"]:
                assert np.array_equal(step["positions"].astype("f4"), np.array(init["positions"], dtype="f4"))
                assert np.array_equal(
                    step["velocities"].astype("f4"), np.array(init["velocities"], dtype="f4")
                )
            if step["step"] == 1:
                one = response[0]
                dt = init["dt"]
                pred = np.array(init["positions"]) + dt * (
                    np.array(init["velocities"]) + 0.5 * dt * one["forces"]
                )
                assert np.max(abs(pred - step["positions"])) < 2e-6
                v = np.array(init["velocities"]) + 0.5 * dt * (one["forces"] + step["forces"])
                assert np.max(abs(v - step["velocities"])) < 2.0e-6
            output.append(row)
    outfile.write_text(json.dumps(output, indent=2), encoding="utf-8")
