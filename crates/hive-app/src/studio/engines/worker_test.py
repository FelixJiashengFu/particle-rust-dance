"""Numerical tests for the two optional local dynamics providers."""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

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


class TestLocalEngines(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
