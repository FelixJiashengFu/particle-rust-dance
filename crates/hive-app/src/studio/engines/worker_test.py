"""Numerical tests for the two optional local dynamics providers."""

import ctypes
import io
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

WORKER = Path(__file__).with_name("worker.py")
REQUEST = {
    "box": [9.0, 8.0, 7.0],
    "dt": 0.002,
    "masses": [1.0, 2.0],
    "pairs": [[1.0, 1.0, 2.5], [0.95, 0.8, 2.4], [0.95, 0.8, 2.4], [1.1, 1.0, 2.7]],
    "types": [0, 1, 0],
    "positions": [[8.9999, 3, 3], [1.15, 3, 3], [5, 6, 0]],
    "velocities": [[0.5, 0, 0], [0, 0.1, 0], [0, 0, 0]],
}


def run(engine, data=REQUEST):
    init = dict(data, engine=engine)
    lines = [json.dumps(init), "1", "14"]
    reply = subprocess.run(
        [sys.executable, "-I", "-u", str(WORKER)],
        input="\n".join(lines) + "\n",
        check=False,
        capture_output=True,
        text=True,
        timeout=35,
    )
    if reply.returncode:
        detail = (reply.stdout + reply.stderr).strip()
        raise AssertionError(f"{engine} exited with {reply.returncode}. {detail[-1800:]}")
    rows = [json.loads(line) for line in reply.stdout.splitlines()]
    if not rows or "error" in rows[-1]:
        raise AssertionError(rows or reply.stderr)
    return rows


class TestMpiStartup(unittest.TestCase):
    def test_only_the_selected_interpreters_missing_mpich_library_is_preloaded(self):
        start = runpy.run_path(str(WORKER))["open_lammps"]
        for platform, library in [("linux", "libmpi.so.12"), ("darwin", "libmpi.12.dylib")]:
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as prefix:
                mpi = Path(prefix) / "lib" / library
                mpi.parent.mkdir()
                mpi.touch()
                constructor = Mock(side_effect=[OSError(f"{library}: unavailable"), "connected"])
                with (
                    patch.object(sys, "platform", platform),
                    patch.object(sys, "prefix", prefix),
                    patch.dict(sys.modules, lammps=SimpleNamespace(lammps=constructor)),
                    patch.dict(os.environ),
                    patch.object(ctypes, "CDLL") as load,
                ):
                    os.environ.pop("UCX_TLS", None)
                    self.assertEqual(start(), "connected")
                    self.assertEqual(Path(load.call_args.args[0]), mpi)
                    self.assertEqual(load.call_count, 1)
                    self.assertEqual(os.getenv("UCX_TLS"), "self,sm,tcp" if platform == "linux" else None)

    def test_does_not_replace_configured_transports_or_mask_other_load_errors(self):
        start = runpy.run_path(str(WORKER))["open_lammps"]
        constructor = Mock(side_effect=OSError("libother.so: unavailable"))
        with (
            patch.object(sys, "platform", "linux"),
            patch.dict(sys.modules, lammps=SimpleNamespace(lammps=constructor)),
            patch.dict(os.environ, UCX_TLS="self"),
            patch.object(ctypes, "CDLL") as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "libother.so"):
                start()
            self.assertEqual(os.getenv("UCX_TLS"), "self")
            constructor.assert_called_once()
            load.assert_not_called()


class TestLocalEngines(unittest.TestCase):
    def test_streamed_frames_match_the_reference_at_the_studio_precision(self):
        settings = dict(REQUEST, masses=[1.0], pairs=REQUEST["pairs"][:1], types=[0, 0, 0])
        for engine in ("openmm", "lammps"):
            for data in (REQUEST, settings):
                with self.subTest(engine=engine, species=len(data["masses"])):
                    expected = run(engine, data)
                    request = json.dumps(dict(data, engine=engine)) + "\n1\n14\n"
                    p = subprocess.run(
                        [sys.executable, "-I", "-u", str(WORKER), "--binary-v1"],
                        input=request.encode(),
                        capture_output=True,
                        check=True,
                        timeout=35,
                    )
                    stream = io.BytesIO(p.stdout)
                    for row in expected:
                        header = json.loads(stream.readline())
                        n = len(data["types"])
                        self.assertEqual(header.get("count"), n)
                        for key in ("provider", "step", "energy"):
                            self.assertEqual(row[key], header[key])
                        for key, dtype in [("positions", "<f8"), ("velocities", "<f4"), ("forces", "<f4")]:
                            block = np.asarray(row[key], dtype=dtype)
                            self.assertEqual(block.shape, (n, 3))
                            self.assertEqual(stream.read(block.nbytes), block.tobytes())
                    self.assertEqual(stream.read(), b"")

    def test_unchanged_lammps_run_can_continue_across_batch_boundaries(self):
        module = runpy.run_path(str(WORKER))
        for name in ("Lammps", "OpenMM"):
            with self.subTest(name=name):
                # A uniform interaction table and a one-species model describe the same particles.
                simple = dict(REQUEST, masses=[1.0], pairs=REQUEST["pairs"][:1], types=[0, 0, 0])
                expanded = dict(simple, masses=[1.0, 1.0], pairs=simple["pairs"] * 4, types=[0, 1, 0])
                left, right = [module[name](data) for data in (simple, expanded)]
                left.advance(0)
                right.advance(0)
                for steps in [1, 14, 2, 30, 53]:
                    observed = left.advance(steps)
                reference = right.advance(100)
                for key in ("positions", "velocities", "forces", "energy"):
                    np.testing.assert_allclose(observed[key], reference[key], atol=1e-10, rtol=1e-10)
                if name == "Lammps":
                    left.sim.close()
                    right.sim.close()

    def test_failure_names_the_provider_and_includes_the_worker_diagnostic(self):
        with self.assertRaisesRegex(AssertionError, "missing-provider.*error"):
            run("missing-provider")

    def test_real_force_and_full_step_velocity(self):
        for engine in ("openmm", "lammps"):
            with self.subTest(engine=engine):
                init, one, last = run(engine)
                self.assertEqual([init["step"], one["step"], last["step"]], [0, 1, 15])
                self.assertIn(engine, init["provider"].lower())
                sigma, eps, cut = REQUEST["pairs"][1]

                def force(r, sigma=sigma, eps=eps):
                    c = (sigma / r) ** 6
                    return (24 * eps / r) * c * (2 * c - 1)

                fx = force(cut) - force(1.1501)
                self.assertAlmostEqual(init["forces"][0][0], fx, places=6)
                x = REQUEST["positions"][0][0]
                dt = REQUEST["dt"]
                self.assertAlmostEqual(one["positions"][0][0], x + dt * (0.5 + 0.5 * dt * fx), places=8)
                self.assertGreater(one["positions"][0][0], 9)
                self.assertAlmostEqual(
                    one["velocities"][0][0], 0.5 + 0.5 * dt * (fx + one["forces"][0][0]), places=7
                )
                self.assertEqual(last["velocities"][2], [0.0, 0.0, 0.0])
                self.assertTrue(math.isfinite(last["energy"]))

    def test_independent_engines_agree_after_crossing_the_box(self):
        a, b = [run(engine)[-1] for engine in ("openmm", "lammps")]
        self.assertAlmostEqual(a["energy"], b["energy"], places=6)
        for key in ("positions", "velocities", "forces"):
            for p, q in zip(a[key], b[key], strict=True):
                for x, y in zip(p, q, strict=True):
                    self.assertAlmostEqual(x, y, places=6)


class TestPlatformSelection(unittest.TestCase):
    def test_unknown_platform_or_device_never_falls_back(self):
        worker = runpy.run_path(str(WORKER))
        with patch.dict(os.environ, PARTICLE_DANCE_OPENMM_PLATFORM="unknown"):
            with self.assertRaisesRegex(ValueError, "platform"):
                worker["OpenMM"](REQUEST)
        with patch.dict(os.environ, PARTICLE_DANCE_EXPECT_GPU="RTX 2080"):
            with self.assertRaisesRegex(RuntimeError, "Requested GPU"):
                worker["check_device"]("Another device")
            worker["check_device"]("NVIDIA GeForce RTX 2080")

    @unittest.skipUnless(os.getenv("HIVE_TEST_OPENMM_CUDA") == "1", "requires an NVIDIA test host")
    def test_cuda_mixed_and_double_integrate_the_same_periodic_pair(self):
        # Studio sends f32 interaction coefficients. Exercise both its
        # multi-species table and the one-species benchmark expression.
        table = np.asarray(REQUEST["pairs"], dtype=np.float32).astype(float).tolist()
        self.check_cuda_pair(dict(REQUEST, pairs=table))
        self.check_cuda_pair(dict(REQUEST, masses=[1.0], pairs=table[:1], types=[0, 0, 0]))

    def check_cuda_pair(self, data):
        with patch.dict(os.environ, PARTICLE_DANCE_OPENMM_PLATFORM="Reference"):
            reference = run("openmm", data)
        for precision in ("mixed", "double"):
            with (
                self.subTest(precision=precision, species=len(data["masses"])),
                patch.dict(
                    os.environ,
                    PARTICLE_DANCE_OPENMM_PLATFORM="CUDA",
                    PARTICLE_DANCE_OPENMM_PRECISION=precision,
                ),
            ):
                frames = run("openmm", data)
                for expected, actual in zip(reference, frames, strict=True):
                    self.assertIn(f"CUDA 0 / {precision} /", actual["provider"])
                    self.assertEqual(expected["step"], actual["step"])
                    for key in ("positions", "velocities", "forces", "energy"):
                        # Mixed CUDA computes forces in single precision. The
                        # stricter Reference assertions above stay unchanged.
                        limit = 1e-8
                        if precision == "mixed":
                            limit = 2e-5 if key == "forces" else 1e-6
                        np.testing.assert_allclose(actual[key], expected[key], atol=limit, rtol=0)
                self.assertGreater(frames[1]["positions"][0][0], REQUEST["box"][0])


if __name__ == "__main__":
    unittest.main()
