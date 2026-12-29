"""Local, isolated Studio worker for periodic force-shifted LJ dynamics.

One JSON initialization message followed by integer step counts. Simulation units are
numerically mapped to nm, ps, dalton and kJ/mol in OpenMM and LJ units in LAMMPS.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np


class OpenMM:
    def __init__(self, data):
        import openmm as mm

        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*np.diag(data["box"]))
        expression = "step(rc-r)*4*eps*(u*(u-1)-c*(c-1)+6*(r/rc-1)*c*(2*c-1));u=(sig/r)^6; c=(sig/rc)^6"
        pairs = np.asarray(data["pairs"], dtype=float)
        n = len(data["masses"])
        if n == 1:
            # A single species has one constant triplet, shared by every pair.
            force = mm.CustomNonbondedForce(expression)
            for name, value in zip(["sig", "eps", "rc"], pairs[0], strict=True):
                force.addGlobalParameter(name, float(value))
        else:
            force = mm.CustomNonbondedForce(
                expression + ";sig=sigma(t1,t2); eps=epsilon(t1,t2); rc=cutoff(t1,t2)"
            )
            force.addPerParticleParameter("t")
            for name, values in zip(["sigma", "epsilon", "cutoff"], pairs.T, strict=True):
                force.addTabulatedFunction(name, mm.Discrete2DFunction(n, n, values))
        force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(float(max(pairs[:, 2])))
        force.setUseLongRangeCorrection(False)
        for kind in data["types"]:
            system.addParticle(data["masses"][kind])
            force.addParticle([] if n == 1 else [kind])
        system.addForce(force)
        # Export full-step velocities, not leapfrog's half-step velocities.
        verlet = mm.CustomIntegrator(data["dt"])
        verlet.addComputePerDof("v", "v+0.5*dt*f/m")
        verlet.addComputePerDof("x", "x+dt*v")
        verlet.addComputePerDof("v", "v+0.5*dt*f/m")
        self.context = mm.Context(system, verlet, mm.Platform.getPlatformByName("Reference"))
        self.context.setPositions(data["positions"])
        self.context.setVelocities(data["velocities"])
        self.provider = f"OpenMM {mm.__version__} / Reference"

    def advance(self, steps):
        from openmm import unit

        if steps:
            self.context.getIntegrator().step(steps)
        state = self.context.getState(positions=True, velocities=True, forces=True, energy=True)
        units = unit.md_unit_system
        return {
            "positions": state.getPositions(asNumpy=True).value_in_unit_system(units),
            "velocities": state.getVelocities(asNumpy=True).value_in_unit_system(units),
            "forces": state.getForces(asNumpy=True).value_in_unit_system(units),
            "energy": state.getPotentialEnergy().value_in_unit_system(units),
        }


def start_with_mpich_fallback(factory):
    args = ["-screen", "none", "-log", "none", "-nocite"]
    try:
        return factory(cmdargs=args)
    except OSError as error:
        # PyPI installs MPICH under the venv, outside some Unix loader search paths.
        # Preserve working system installations and never search the current directory.
        name = {"linux": "libmpi.so.12", "darwin": "libmpi.12.dylib"}.get(sys.platform)
        if not name or name not in str(error):
            raise
        library = Path(sys.prefix) / "lib" / name
        if not library.is_absolute() or not library.is_file():
            raise
        import ctypes

        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        return factory(cmdargs=args)


def open_lammps():
    if sys.platform == "linux":
        # This worker has a single MPI rank. Some VMs expose unusable RDMA interfaces.
        os.environ.setdefault("UCX_TLS", "self,sm,tcp")
    try:
        from lammps import lammps

        return start_with_mpich_fallback(lammps)
    except (ImportError, OSError) as error:
        dependency = (
            "The Windows wheel needs the Microsoft MPI runtime (msmpisetup.exe)."
            if sys.platform == "win32"
            else "For the PyPI wheel install MPICH with pip install 'lammps[mpi]'."
        )
        raise RuntimeError(f"Could not load LAMMPS. {dependency} {error}") from error


class Lammps:
    def __init__(self, data):
        self.sim = sim = open_lammps()
        if not sim.has_style("pair", "lj/smooth/linear"):
            raise RuntimeError("LAMMPS needs the EXTRA-PAIR package (lj/smooth/linear)")
        self.provider = f"LAMMPS {sim.version()} / lj/smooth/linear"
        self.box = np.asarray(data["box"], dtype=float)
        lx, ly, lz = self.box
        cmd = sim.command
        cmd("units lj")
        cmd("atom_style atomic")
        cmd("atom_modify map array sort 0 0.0")
        cmd("boundary p p p")
        cmd(f"region cell block 0 {lx} 0 {ly} 0 {lz} units box")
        count = len(data["masses"])
        cmd(f"create_box {count} cell")
        for i, mass in enumerate(data["masses"], start=1):
            cmd(f"mass {i} {float(mass)}")
        n = len(data["positions"])
        types = [int(t) + 1 for t in data["types"]]
        positions = np.asarray(data["positions"], dtype=float).ravel()
        velocities = np.asarray(data["velocities"], dtype=float).ravel()
        if sim.create_atoms(n, list(range(1, n + 1)), types, positions, velocities) != n:
            raise RuntimeError("LAMMPS did not accept every particle")
        cutoff = max(float(pair[2]) for pair in data["pairs"])
        cmd(f"pair_style lj/smooth/linear {cutoff}")
        for i in range(count):
            for j in range(i, count):
                sigma, eps, rc = map(float, data["pairs"][i * count + j])
                cmd(f"pair_coeff {i + 1} {j + 1} {eps} {sigma} {rc}")
        cmd("fix verlet all nve")
        cmd(f"timestep {float(data['dt'])}")
        cmd("thermo_style custom step pe")
        cmd("thermo_modify norm no lost error")
        cmd("neigh_modify every 1 delay 0 check yes")
        self.initialized = False

    def advance(self, steps):
        # The worker only integrates and reads. Every model edit creates a new worker.
        pre = "no" if self.initialized else "yes"
        self.sim.command(f"run {steps} pre {pre} post no")
        self.initialized = True

        def gather(name, kind=1):
            return np.ctypeslib.as_array(self.sim.gather_atoms(name, kind, 3)).reshape(-1, 3).copy()

        x = gather("x") + self.box * gather("image", 0)
        return {
            "positions": x,
            "velocities": gather("v"),
            "forces": gather("f"),
            "energy": self.sim.get_thermo("pe"),
        }


def write_frame(stream, frame):
    """One bounded header, then XYZ blocks in the exact types used by Studio."""
    n = len(frame["positions"])
    blocks = [
        np.ascontiguousarray(frame[key], dtype=dtype)
        for key, dtype in (("positions", "<f8"), ("velocities", "<f4"), ("forces", "<f4"))
    ]
    if not all(a.shape == (n, 3) and np.isfinite(a).all() for a in blocks):
        raise ValueError("Invalid engine frame")
    header = {k: frame[k] for k in ("step", "provider", "energy")}
    header["count"] = n
    line = json.dumps(header, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    for part in (line, *blocks):
        view = memoryview(part).cast("B")
        while view:
            written = stream.write(view)
            if not written:
                raise BrokenPipeError("Studio frame stream closed")
            view = view[written:]
    stream.flush()


def main():
    binary = sys.argv[1:] == ["--binary-v1"]
    data = json.loads(sys.stdin.readline())
    engine = {"openmm": OpenMM, "lammps": Lammps}[data["engine"]](data)
    step = 0
    increment = 0
    while True:
        frame = engine.advance(increment)
        step += increment
        frame.update(step=step, provider=engine.provider)
        if binary:
            write_frame(sys.stdout.buffer, frame)
        else:
            # Human-readable standalone protocol retained for independent checks.
            print(
                json.dumps(frame, default=np.ndarray.tolist, allow_nan=False, separators=(",", ":")),
                flush=True,
            )
        line = sys.stdin.readline()
        if not line:
            return
        increment = int(line)
        if not 0 < increment <= 100000:
            raise ValueError("Step count out of range")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"error": str(error)[:1000]}), flush=True)
        sys.exit(1)
