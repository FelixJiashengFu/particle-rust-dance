"""Cross-check the packaged 216-atom LJ fluid with OpenMM's Reference platform.

The numerical units are one nanometre, one dalton, one ps and one kJ/mol.
Only the initial frame comes from Particle/Dance for the trajectory comparison.
A second check recomputes energy and every force at each final native frame.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

EXAMPLE = Path(__file__).resolve().parents[2] / "tools/examples/cpu-f64.yml"


def generate(binary, engine, seed, steps):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "frame.json"
        subprocess.run(
            [
                binary,
                "run",
                EXAMPLE,
                "--backend",
                engine,
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--out-f64",
                output,
            ],
            env=dict(os.environ, RAYON_NUM_THREADS="4"),
            capture_output=True,
            check=True,
        )
        doc = json.loads(output.read_text(encoding="utf-8"))
    if doc["backend"] != engine or doc["step"] != steps or len(doc["particles"]) != 216:
        raise ValueError("unexpected frame")
    return doc


def column(frame, name):
    return np.array([p[name] for p in sorted(frame["particles"], key=lambda p: p["id"])])


def reference(frame, engine, dt):
    system = mm.System()
    # Differentiate the energy with OpenMM. Explicitly disable the dispersion tail.
    pair = mm.CustomNonbondedForce("4*(r^(-12)-r^(-6))-4*(rc^(-12)-rc^(-6))+(r-rc)*24*(2*rc^(-13)-rc^(-7))")
    pair.addGlobalParameter("rc", 2.5)
    pair.setNonbondedMethod(pair.CutoffPeriodic)
    pair.setCutoffDistance(2.5)
    pair.setUseLongRangeCorrection(False)
    for mass in column(frame, "mass"):
        system.addParticle(mass)
        pair.addParticle([])
    system.addForce(pair)
    system.setDefaultPeriodicBoxVectors(*np.diag(frame["box_size"]))
    integrator = mm.CustomIntegrator(dt)
    w = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    for weight in (w, 1.0 - 2.0 * w, w) if engine == "cpu-yoshida4" else (1.0,):
        kick = f"v + ({weight!r})*0.5*dt*f/m"
        integrator.addComputePerDof("v", kick)
        integrator.addComputePerDof("x", f"x + ({weight!r})*dt*v")
        integrator.addComputePerDof("v", kick)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(column(frame, "position"))
    context.setVelocities(column(frame, "velocity"))
    return context, integrator


def compare(binary, engine, seed):
    initial = generate(binary, engine, seed, 0)
    early = generate(binary, engine, seed, 100)
    late = generate(binary, engine, seed, 1000)
    context, integrator = reference(initial, engine, early["time"] / early["step"])
    integrator.step(early["step"])
    result = context.getState(getPositions=True, getVelocities=True)
    x = result.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    v = result.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    dx = float(np.max(np.abs(x - column(early, "unwrapped"))))
    dv = float(np.max(np.abs(v - column(early, "velocity"))))
    context.setPositions(column(late, "position"))
    single = context.getState(getEnergy=True, getForces=True)
    e = single.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f = single.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    de = abs(e - late["totals"]["potential_energy"])
    df = float(np.max(np.abs(f - column(late, "force"))))
    errors = dict(max_dx_100=dx, max_dv_100=dv, abs_du_1000=de, max_df_1000=df)
    if not all(np.isfinite(x) and x < 1e-8 for x in errors.values()):
        raise ValueError(f"{engine} seed {seed}: {errors}")
    print(engine, seed, errors, flush=True)
    return dict(backend=engine, seed=seed, **errors)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    binary = args.candidate.resolve(strict=True)
    rows = [compare(binary, engine, seed) for engine in ("cpu-f64", "cpu-yoshida4") for seed in (42, 43, 44)]
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(
            {"platform": "Reference", "openmm": mm.__version__, "cases": rows},
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
