"""Velocity rescaling and energy minimization in the research server."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import _paths  # noqa: F401
from research_mcp_pkg.curves import _read_thermo_csv
from research_mcp_pkg.io import _directory
from research_mcp_pkg.projections import _project_seed_summary
from test_research_mcp_sweep_parity import _make_run_doc


def _document() -> dict[str, Any]:
    return _make_run_doc(seed=17, cond_idx=0, params={}, include_curves=False, trajectory_analyses=None)


class DynamicsProjectionTests(unittest.TestCase):
    def test_the_conserved_energy_is_passed_on_when_a_run_has_one(self) -> None:
        document = _document()
        plain = _project_seed_summary(document, 17)
        self.assertNotIn("conserved_energy", plain["thermodynamics"])
        self.assertNotIn("minimization", plain)
        energy = dict(
            initial=-500.0,
            latest=-499.5,
            exchanged=12.25,
            largest_change_per_particle=0.001,
            largest_change_step=300,
            degrees_of_freedom=372.0,
        )
        document["thermodynamics"]["conserved_energy"] = dict(energy)
        document["thermostat"] = "VelocityRescale"
        projected = _project_seed_summary(document, 17)
        self.assertEqual(projected["thermostat"], "VelocityRescale")
        self.assertEqual(projected["thermodynamics"]["conserved_energy"], energy)
        document["thermodynamics"]["conserved_energy"]["exchanged"] = "much"
        with self.assertRaises(ValueError):
            _project_seed_summary(document, 17)

    def test_the_series_may_end_with_the_conserved_energy(self) -> None:
        for more in ("conserved_energy", "volume,conserved_energy"):
            with tempfile.TemporaryDirectory() as folder:
                header = f"step,time,temperature,A_msqv,A_count,{more}\n"
                values = ",".join(["-2.5"] * len(more.split(",")))
                (Path(folder) / "run_thermo.csv").write_text(header + f"5,0.02,1.0,3.0,125,{values}\n")
                with _directory(folder) as opened:
                    rows, *_ = _read_thermo_csv(opened, "run_thermo.csv", 0, 10)
            self.assertEqual(rows[0]["conserved_energy"], -2.5)

    def test_the_end_of_a_minimization_is_passed_on(self) -> None:
        document = _document()
        end = dict(converged=True, stuck=False, max_force=0.0008, force_evaluations=214)
        document["minimization"] = dict(end)
        projected = _project_seed_summary(document, 17)["minimization"]
        self.assertEqual(projected, {**end, "force_tolerance": None})


if __name__ == "__main__":
    unittest.main()
