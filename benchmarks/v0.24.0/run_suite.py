"""Run independent, counterbalanced Particle/Dance GPU trials. Use the CUDA-enabled build."""

import argparse
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from telemetry import Card

HERE = Path(__file__).resolve().parent
PROGRAM = next(
    (
        p
        for p in [
            HERE / "app/target/release/particle-hive-rs.exe",
            HERE / "../../target/release/particle-hive-rs.exe",
            HERE / "particle-dance.exe",
        ]
        if p.is_file()
    ),
    None,
)
ENGINES = ("wgpu", "cuda", "openmm", "lammps")
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SIZES = (6, 10, 16, 20)
SCHEDULE = [(side, batch) for side in SIZES for batch in (4, 250, 1000)] + [(10, b) for b in (1, 16, 64)]


def groups(suite):
    if suite == "main":
        return SCHEDULE, ENGINES, 8
    if suite == "control":
        return [(s, 4) for s in SIZES[:3]], ("ommref", "lmpcpu", "ommdouble", "lmpdouble"), 4
    if suite == "memory":
        return [(10, 4), (16, 4)], ENGINES, 4
    if suite == "long":
        return [(6, 100), (10, 100), (16, 100)], ENGINES, 3
    if suite == "pilot":
        return [(s, 250) for s in SIZES], ("cuda1", "cuda4", "cuda8", "cuda16"), 4
    raise ValueError(suite)


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def store(path, value):
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(value, fp, ensure_ascii=False, allow_nan=False, indent=1)
        fp.write("\n")


@dataclass(frozen=True)
class Job:
    suite: str
    side: int
    batch: int
    trial: int
    mode: str
    seed: int = 42
    warm: int = 20
    steps: int = 1000
    xyz: bool = True

    @property
    def name(self):
        return f"{self.suite}-{self.side**3:04}-b{self.batch:04}-s{self.seed}-r{self.trial:02}-{self.mode}"

    @property
    def engine(self):
        if self.mode.startswith(("omm", "openmm")):
            return "openmm"
        if self.mode.startswith(("lmp", "lammps")):
            return "lammps"
        if self.mode.startswith("cuda"):
            return "cuda"
        if self.mode == "wgpu":
            return "native"
        raise ValueError(self.mode)


def plan(suite):
    cells, labels, repeats = groups(suite)
    rng = random.Random(802041)
    cells = cells.copy()
    offset = {p: rng.randrange(4) for p in cells}
    jobs = []
    for rep in range(repeats):
        rng.shuffle(cells)
        for side, batch in cells:
            order = WILLIAMS[(offset[side, batch] + rep) % 4]
            for i in order:
                opts = dict(xyz=rep == 0)
                if suite == "long":
                    opts = dict(seed=[42, 137, 9001][rep], warm=0, steps=50000, xyz=True)
                elif suite == "memory":
                    opts = dict(steps=4000, xyz=False)
                elif suite == "pilot":
                    opts = dict(seed=1789, steps=1000, xyz=False)
                jobs.append(Job(suite, side, batch, rep + 1, labels[i], **opts))
    return jobs


def endpoint(d, n):
    if "particles" not in d:
        return
    atoms = d["particles"]
    assert len(atoms) == n
    h = hashlib.sha256()
    for i, x in enumerate(atoms):
        assert x["id"] == i
        h.update(struct.pack("<I6f", i, *x["xyz"], *x["velocity"]))
    assert h.hexdigest() == d["phase_sha256"]


def verify(job, d):
    assert d["schema"] == "particle-dance.engine-bench.v1"
    assert d["count"] == job.side**3 and d["side"] == job.side and d["engine"] == job.engine
    assert d["steps"] == job.steps and d["warmup"] == job.warm and d["batch"] == job.batch
    assert d["seed"] == job.seed and d["threads"] == 8
    assert "RTX 2080" in d["adapter"]
    if job.suite in ("main", "control", "reference", "long", "memory"):
        assert d["version"] == "0.24.0"
        assert d["adapter_type"] == "DiscreteGpu" and d["adapter_backend"] in ("Dx12", "Vulkan")
        if job.mode == "cuda":
            team = 16 if job.side**3 <= 1024 else (8 if job.side**3 <= 4096 else 4)
            assert d["cuda_dispatch"]["threads_per_particle"] == team
            assert 0 <= d["cuda_dispatch"]["graph_steps"] <= job.batch
        else:
            assert "cuda_dispatch" not in d
    p = d["provider"]
    if job.mode == "ommref":
        assert "Reference" in p
    elif job.mode == "lmpcpu":
        assert p.startswith("LAMMPS") and "kk/" not in p and "CUDA" not in p
    else:
        assert "RTX 2080" in p, p
        if job.mode != "wgpu":
            assert "CUDA" in p, p
        if job.engine in ("openmm", "lammps"):
            assert ("double" if "double" in job.mode else "mixed") in p, p
            if job.engine == "lammps":
                assert all(
                    s in p for s in ("lj/smooth/linear/kk/device", "nve/kk/device", "Kokkos CUDA 0")
                ), p
    assert d["initial"]["step"] == 0 and d["final"]["step"] == job.steps + job.warm
    assert math.isclose(d["final"]["time"], (job.steps + job.warm) * 0.002, rel_tol=1e-6)
    assert abs(d["dt"] - 0.002) < 1e-8 and abs(d["box_edge"] - 7.6 * job.side / 6) < 3e-6
    for k in ("initial", "final"):
        assert ("particles" in d[k]) == job.xyz
        endpoint(d[k], job.side**3)
    t = job.warm
    assert len(d["batches"]) == math.ceil(job.steps / job.batch)
    for i, f in enumerate(d["batches"]):
        assert 0 <= f["submit_ms"] <= f["elapsed_ms"]
        assert f["steps"] == min(job.batch, job.steps - job.batch * i)
        t += f["steps"]
        assert f["step"] == t
        assert math.isfinite(f["energy"]) and math.isfinite(f["virial"])
        assert math.isclose(f["kinetic"] + f["potential"], f["energy"], abs_tol=1e-9)
    duration = sum(x["elapsed_ms"] for x in d["batches"])
    assert math.isclose(duration, d["elapsed_ms"], rel_tol=1e-9)
    assert math.isclose(job.steps * 1000 / duration, d["steps_per_second"], rel_tol=1e-9)
    assert d["timed_end_unix_us"] >= d["timed_start_unix_us"]


def env_for(job, wsl):
    cuda_precision = "double" if "double" in job.mode else "mixed"
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="8",
        PARTICLE_DANCE_EXPECT_GPU="RTX 2080",
        PARTICLE_DANCE_OPENMM_PLATFORM="Reference" if job.mode == "ommref" else "CUDA",
        PARTICLE_DANCE_OPENMM_PRECISION=cuda_precision,
        PARTICLE_DANCE_LAMMPS_WSL=wsl,
        PARTICLE_DANCE_KOKKOS_MODE="cpu" if job.mode == "lmpcpu" else cuda_precision,
    )
    env.pop("PARTICLE_DANCE_CUDA_TEAM", None)
    env.pop("PARTICLE_DANCE_CUDA_GRAPHS", None)
    env.pop("PARTICLE_DANCE_KOKKOS_CUDA", None)
    if job.engine == "lammps":
        env.pop("PARTICLE_DANCE_PYTHON", None)
        env.pop("HIVE_GUI_PYTHON", None)
    if job.suite == "pilot":
        env["PARTICLE_DANCE_CUDA_TEAM"] = job.mode.removeprefix("cuda")
    return env


def wait_for_trial(child, job, samples, card, start):
    if job.suite != "memory":
        child.wait(timeout=840)
        return
    while child.poll() is None:
        samples.append(card.sample())
        if time.perf_counter() - start > 600:
            raise TimeoutError(job.name)
        time.sleep(0.048)


def measure(job, program, python, wsl, folder, card):
    data = folder / (job.name + ".json")
    evidence = folder / (job.name + ".measurement.json")
    log = folder / (job.name + ".log")
    if evidence.exists() and data.exists():
        verify(job, read(data))
        assert read(evidence)["json_sha256"] == sha(data)
        return
    if data.exists() or log.exists() or evidence.exists():
        raise FileExistsError(f"Inspect the interrupted or invalid attempt for {job.name} before resuming")
    argv = [
        str(program),
        "engine-bench",
        "--engine",
        job.engine,
        "--side",
        str(job.side),
        "--seed",
        str(job.seed),
        "--warmup",
        str(job.warm),
        "--steps",
        str(job.steps),
        "--batch",
        str(job.batch),
        "--out-json",
        str(data),
    ]
    if job.xyz:
        argv.append("--coordinates")
    if job.engine == "openmm":
        argv += ["--python", str(python)]
    samples = []
    startup = card.sample()
    with log.open("xb") as fp:
        start = time.perf_counter()
        child = subprocess.Popen(
            argv,
            cwd=folder,
            stdout=fp,
            stderr=subprocess.STDOUT,
            env=env_for(job, wsl),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            wait_for_trial(child, job, samples, card, start)
        except BaseException:
            if child.poll() is None:
                child.kill()
                child.wait()
            raise
    wall = 1000 * (time.perf_counter() - start)
    finish = card.sample()
    if child.returncode:
        raise RuntimeError(job.name + " " + log.read_text("utf8", errors="replace")[-1000:])
    d = read(data)
    verify(job, d)
    meta = dict(
        job=asdict(job), wall_ms=wall, before=startup, after=finish, telemetry=samples, json_sha256=sha(data)
    )
    store(evidence, meta)
    print(
        job.name,
        f"{d['steps_per_second']:.2f} steps/s  activation {d['activation_ms']:.2f} ms",
        d["provider"],
        d["initial"]["phase_sha256"][:10],
        d["final"]["phase_sha256"][:10],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["smoke", "pilot", "main", "memory", "control", "long", "reference"])
    p.add_argument("--exe", type=Path, default=PROGRAM)
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--wsl", default=os.environ.get("PARTICLE_DANCE_LAMMPS_WSL", ""))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+", default=ENGINES)
    p.add_argument("--side", type=int, default=6)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    if not __debug__:
        p.error("The validation steps require normal Python assertions")
    if args.exe is None or not args.exe.is_file():
        p.error("Provide --exe with the path to particle-dance.exe")
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    if args.suite == "smoke":
        jobs = [Job("smoke", args.side, args.batch, 1, e, steps=args.steps) for e in args.only]
    elif args.suite == "reference":
        jobs = [Job("reference", 20, 4, 1, "ommref")]
    else:
        jobs = plan(args.suite)
    if any(j.engine == "lammps" for j in jobs) and not (args.wsl.startswith("/") or args.wsl == "home"):
        p.error("Provide --wsl home or an absolute WSL runtime directory")
    card = Card()
    program = args.exe.absolute()
    python = args.python.absolute()
    meta = dict(
        binary_sha256=sha(program),
        card=card.name,
        driver=card.driver,
        suite=args.suite,
        jobs=[asdict(j) for j in jobs],
    )
    file = folder / "plan.json"
    if file.exists():
        assert meta == read(file), "Cannot change executable, GPU or plan in a partial directory"
    else:
        store(file, meta)
    try:
        for idx, j in enumerate(jobs):
            if not (folder / (j.name + ".measurement.json")).is_file():
                print(f"[{idx + 1}/{len(jobs)}]", end=" ", flush=True)
            measure(j, program, python, args.wsl, folder, card)
        print("Completed", len(jobs), "runs.", flush=True)
    finally:
        card.close()


if __name__ == "__main__":
    main()
