"""Tests for structured status='unavailable' responses across inapplicable MCP tools."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401

_MCP_TESTS = str(Path(__file__).resolve().parent / "research_mcp")
if _MCP_TESTS not in sys.path:
    sys.path.insert(0, _MCP_TESTS)

from fixtures import (  # noqa: E402
    make_rich_lab_bundle as _make_rich_lab_bundle,
)
from fixtures import (  # noqa: E402
    make_rich_sweep_bundle as _make_rich_sweep_bundle,
)
from fixtures import (  # noqa: E402
    make_v1_bundle,
    make_zao_bundle,
)


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPUnavailableResponsesTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        research_dir = make_v1_bundle(self.root, "study-research")
        sweep_dir = _make_rich_sweep_bundle(self.root, "study-sweep")
        seed_doc = json.loads((sweep_dir / "run_c000_s17.json").read_text(encoding="utf-8"))
        seed_doc["provenance"]["seed"] = 7
        (research_dir / "seed-7.json").write_text(json.dumps(seed_doc), encoding="utf-8")
        _make_rich_lab_bundle(self.root, "study-lab")
        make_zao_bundle(self.root, "study-zao")

    def test_inapplicable_tools_return_structured_unavailable_payloads(self):
        from research_mcp import (
            _directory,
            _thermo_curve,
            paired_comparison_data,
            zao_conformer_summary_data,
        )

        with _directory(self.root) as root_fd:
            # thermo_curve on zao
            tc = _thermo_curve(root_fd, "study-zao", 42, 0, 10)
            self.assertEqual(tc["study"], "study-zao")
            self.assertEqual(tc["study_kind"], "zao")
            self.assertEqual(tc["status"], "unavailable")
            self.assertEqual(tc["reason"], "not_applicable")
            self.assertIsInstance(tc["message"], str)
            self.assertTrue(tc["message"])
            self.assertEqual(tc["rows"], [])
            self.assertIsNone(tc["next_offset"])

            # paired_comparison on research and zao
            for study, kind in (("study-research", "research"), ("study-zao", "zao")):
                pc = paired_comparison_data(root_fd, study, 0, 1, "temperature")
                self.assertEqual(pc["study"], study)
                self.assertEqual(pc["study_kind"], kind)
                self.assertEqual(pc["status"], "unavailable")
                self.assertEqual(pc["reason"], "not_applicable")
                self.assertIsInstance(pc["message"], str)
                self.assertTrue(pc["message"])
                self.assertIsNone(pc["summary"])
                self.assertEqual(pc["pairs"], [])
                self.assertEqual(pc["comparisons"], [])

            # zao_conformer_summary on research, sweep, and lab
            for study, kind in (
                ("study-research", "research"),
                ("study-sweep", "sweep"),
                ("study-lab", "lab"),
            ):
                zs = zao_conformer_summary_data(root_fd, study)
                self.assertEqual(zs["study"], study)
                self.assertEqual(zs["study_kind"], kind)
                self.assertEqual(zs["status"], "unavailable")
                self.assertEqual(zs["reason"], "not_applicable")
                self.assertIsInstance(zs["message"], str)
                self.assertTrue(zs["message"])
                self.assertIsNone(zs["molecule"])
                self.assertEqual(zs["conformers"], [])
                self.assertIsNone(zs["embedding"])

    def test_malformed_arguments_and_missing_studies_still_raise_value_error(self):
        from research_mcp import (
            _directory,
            _thermo_curve,
            paired_comparison_data,
            zao_conformer_summary_data,
        )

        with _directory(self.root) as root_fd:
            # Malformed pagination / condition args on zao still raise ValueError
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "study-zao", 42, -1, 10)
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "study-zao", 42, 0, 0)
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "study-zao", 42, 0, 10, condition=-1)

            # Malformed paired_comparison args on zao and research still raise ValueError
            for study in ("study-zao", "study-research"):
                with self.assertRaises(ValueError):
                    paired_comparison_data(root_fd, study, -1, 1, "temperature")
                with self.assertRaises(ValueError):
                    paired_comparison_data(root_fd, study, 0, 0, "temperature")
                with self.assertRaises(ValueError):
                    paired_comparison_data(root_fd, study, 0, 1, "temperature", p_adjust="invalid")
                with self.assertRaises(ValueError):
                    paired_comparison_data(root_fd, study, 0, 1, "")

            # Missing studies still raise ValueError across all three tools
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "missing-study", 7, 0, 10)
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "missing-study", 0, 1, "temperature")
            with self.assertRaises(ValueError):
                zao_conformer_summary_data(root_fd, "missing-study")

    def test_all_eleven_mcp_tools_return_dicts_across_all_four_study_kinds(self):
        from research_mcp import (
            _directory,
            _thermo_curve,
            list_studies_data,
            order_curve_data,
            order_summary_data,
            paired_comparison_data,
            qm_results_data,
            sampling_diagnostics_data,
            seed_summary_data,
            structure_factor_data,
            study_conditions_data,
            zao_conformer_summary_data,
        )

        cases = [
            ("study-research", 7, "temperature"),
            ("study-sweep", 17, "statistics.thermo.potential.mean"),
            ("study-lab", 17, "angle_rms_deg"),
            ("study-zao", 42, "energy_kcal_mol"),
        ]
        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd)
            self.assertIsInstance(listed, dict)
            self.assertEqual(len(listed["studies"]), 4)
            for study, seed, metric in cases:
                results = [
                    sampling_diagnostics_data(root_fd, study),
                    study_conditions_data(root_fd, study),
                    paired_comparison_data(root_fd, study, 0, 1, metric),
                    _thermo_curve(root_fd, study, seed, 0, 10, condition=0),
                    seed_summary_data(root_fd, study, seed, condition=0),
                    qm_results_data(root_fd, study),
                    order_summary_data(root_fd, study),
                    order_curve_data(root_fd, study, seed),
                    structure_factor_data(root_fd, study, seed=seed),
                    zao_conformer_summary_data(root_fd, study),
                ]
                for res in results:
                    self.assertIsInstance(res, dict)
                    self.assertEqual(res["study"], study)

    def test_lab_structure_factor_unavailable_and_validation(self):
        from research_mcp import _directory, structure_factor_data

        header_only = _make_rich_lab_bundle(self.root, "study-lab-empty-modes")
        (header_only / "modes.csv").write_text("condition,seed,step,h,k,l,kx,ky,kz,s_k\n", encoding="utf-8")

        with _directory(self.root) as root_fd:
            # Exported seed returns available with rows and next_offset
            ok = structure_factor_data(root_fd, "study-lab", seed=17, offset=0, limit=1, condition=0)
            self.assertEqual(ok["status"], "available")
            self.assertEqual(ok["available_seeds"], [17])
            self.assertEqual(len(ok["rows"]), 1)
            self.assertEqual(ok["next_offset"], 1)

            # Exported seed past last row stays available with empty rows
            past = structure_factor_data(root_fd, "study-lab", seed=17, offset=50, limit=10, condition=0)
            self.assertEqual(past["status"], "available")
            self.assertEqual(past["available_seeds"], [17])
            self.assertEqual(past["rows"], [])
            self.assertIsNone(past["next_offset"])

            # Valid non-exported seeds return seed_not_exported
            for seed in (42, 73):
                res = structure_factor_data(root_fd, "study-lab", seed=seed, condition=0)
                self.assertEqual(res["study"], "study-lab")
                self.assertEqual(res["study_kind"], "lab")
                self.assertEqual(res["status"], "unavailable")
                self.assertEqual(res["reason"], "seed_not_exported")
                self.assertEqual(res["condition"], 0)
                self.assertEqual(res["seed"], seed)
                self.assertEqual(res["available_seeds"], [17])
                self.assertEqual(res["rows"], [])
                self.assertIsNone(res["next_offset"])
                self.assertIsInstance(res["message"], str)
                self.assertTrue(res["message"])
                self.assertNotIn(str(self.root), res["message"])

            # Header-only modes.csv returns modes_not_exported
            empty = structure_factor_data(root_fd, "study-lab-empty-modes", seed=17, condition=0)
            self.assertEqual(empty["status"], "unavailable")
            self.assertEqual(empty["reason"], "modes_not_exported")
            self.assertEqual(empty["available_seeds"], [])
            self.assertEqual(empty["rows"], [])
            self.assertIsNone(empty["next_offset"])

            # Unknown seed, invalid condition, and bad pagination still raise ValueError
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "study-lab", seed=999, condition=0)
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "study-lab", seed=17, condition=99)
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "study-lab", seed=17, condition=-1)
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "study-lab", seed=17, offset=-1, limit=10)
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "study-lab", seed=17, offset=0, limit=0)


if __name__ == "__main__":
    unittest.main()
