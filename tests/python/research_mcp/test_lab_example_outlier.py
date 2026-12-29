"""Unit tests for lab example_outlier diagnostics across study_conditions, structure_factor, and seed_summary."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fixtures import make_lab_bundle, make_rich_lab_bundle, make_rich_sweep_bundle  # noqa: E402


def _make_outlier_lab_bundle(
    root: Path,
    name: str,
    *,
    c0_worst: str = "angle_rms",
    c1_worst: str = "energy_per_site",
    c1_is_outlier: bool = False,
    modes_seed: int = 17,
    modes_step: int = 100,
) -> Path:
    folder = make_rich_lab_bundle(root, name)
    study_path = folder / "study.json"
    doc = json.loads(study_path.read_text(encoding="utf-8"))
    doc["conditions"][0]["example"] = {"map": {"step": 100}}
    doc["conditions"][0]["example_outlier"] = {
        "checked_metrics": 4,
        "max_abs_z": 4.8249,
        "worst_metric": c0_worst,
        "threshold": 2.0,
        "is_outlier": True,
        "per_metric_z": {
            "distance_sd": 4.8249,
            "angle_rms_deg": 3.25,
            "potential_per_site": -0.5,
            "shift_rms": None,
        },
    }
    doc["conditions"][1]["example"] = {"map": {"step": 100}}
    doc["conditions"][1]["example_outlier"] = {
        "checked_metrics": 3,
        "max_abs_z": 2.249 if c1_is_outlier else 1.15,
        "worst_metric": c1_worst,
        "threshold": 2.0,
        "is_outlier": c1_is_outlier,
        "per_metric_z": {
            "angle_rms_deg": 0.4,
            "potential_per_site": 2.249 if c1_is_outlier else -1.15,
            "distance_sd": None,
        },
    }
    study_path.write_text(json.dumps(doc), encoding="utf-8")
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
        f"0,{modes_seed},{modes_step},-1,0,0,-0.5,0.0,0.0,1.25\n"
        f"0,{modes_seed},{modes_step},0,1,0,0.0,0.5,0.0,2.50\n"
        f"1,{modes_seed},{modes_step},-2,1,0,-1.0,0.5,0.0,3.75\n",
        encoding="utf-8",
    )
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPLabExampleOutlierTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()

    def test_outlier_and_non_outlier_conditions_normalization_and_seed_summary(self) -> None:
        from research_mcp import _directory, seed_summary_data, study_conditions_data

        _make_outlier_lab_bundle(self.root, "outlier-lab", c0_worst="angle_rms", c1_worst="energy_per_site")
        with _directory(self.root) as root_fd:
            conds = study_conditions_data(root_fd, "outlier-lab", offset=0, limit=10)
            c0_out = conds["conditions"][0]["example_outlier"]
            c1_out = conds["conditions"][1]["example_outlier"]

            self.assertIsNotNone(c0_out)
            self.assertIs(c0_out["is_outlier"], True)
            self.assertEqual(c0_out["checked_metrics"], 4)
            self.assertAlmostEqual(c0_out["max_abs_z"], 4.8249)
            self.assertEqual(c0_out["worst_metric"], "angle_rms_deg")
            self.assertAlmostEqual(c0_out["threshold"], 2.0)
            self.assertEqual(c0_out["example_seed"], 17)
            self.assertEqual(c0_out["example_step"], 100)
            self.assertAlmostEqual(c0_out["per_metric_z"]["distance_sd"], 4.8249)
            self.assertIsNone(c0_out["per_metric_z"]["shift_rms"])

            self.assertIsNotNone(c1_out)
            self.assertIs(c1_out["is_outlier"], False)
            self.assertEqual(c1_out["worst_metric"], "potential_per_site")
            self.assertAlmostEqual(c1_out["max_abs_z"], 1.15)
            self.assertEqual(c1_out["example_seed"], 17)
            self.assertEqual(c1_out["example_step"], 100)

            # seed_summary_data attaches example_outlier and sets is_example_seed only for trials[0].seed
            s17 = seed_summary_data(root_fd, "outlier-lab", 17, condition=0)
            self.assertIs(s17["is_example_seed"], True)
            self.assertEqual(s17["example_outlier"], c0_out)

            s42 = seed_summary_data(root_fd, "outlier-lab", 42, condition=0)
            self.assertIs(s42["is_example_seed"], False)
            self.assertEqual(s42["example_outlier"], c0_out)

            s73 = seed_summary_data(root_fd, "outlier-lab", 73, condition=1)
            self.assertIs(s73["is_example_seed"], False)
            self.assertEqual(s73["example_outlier"], c1_out)

    def test_structure_factor_outlier_metadata_and_match_flag(self) -> None:
        from research_mcp import _directory, structure_factor_data

        _make_outlier_lab_bundle(self.root, "outlier-default", c1_is_outlier=False)
        _make_outlier_lab_bundle(self.root, "outlier-alt-seed", modes_seed=42, modes_step=100)
        _make_outlier_lab_bundle(self.root, "outlier-alt-step", modes_seed=17, modes_step=50)

        with _directory(self.root) as root_fd:
            # Condition 0 is flagged outlier and modes.csv matches (seed 17, step 100)
            sf0 = structure_factor_data(root_fd, "outlier-default", condition=0)
            self.assertIs(sf0["example_outlier"]["is_outlier"], True)
            self.assertEqual(sf0["example_outlier"]["worst_metric"], "angle_rms_deg")
            self.assertIs(sf0["matches_outlier_example"], True)

            # Column projection hiding condition/seed/step still detects match accurately
            sf0_proj = structure_factor_data(
                root_fd, "outlier-default", condition=0, columns=["h", "k", "s_k"]
            )
            self.assertIs(sf0_proj["matches_outlier_example"], True)
            self.assertEqual(list(sf0_proj["rows"][0].keys()), ["h", "k", "s_k"])

            # Condition 1 is NOT flagged outlier -> matches_outlier_example is False
            sf1 = structure_factor_data(root_fd, "outlier-default", condition=1)
            self.assertIs(sf1["example_outlier"]["is_outlier"], False)
            self.assertIs(sf1["matches_outlier_example"], False)

            # Omitted condition returns condition-keyed map and flags match when outlier rows served
            sf_all = structure_factor_data(root_fd, "outlier-default")
            self.assertEqual(set(sf_all["example_outlier"].keys()), {"0", "1"})
            self.assertIs(sf_all["example_outlier"]["0"]["is_outlier"], True)
            self.assertIs(sf_all["example_outlier"]["1"]["is_outlier"], False)
            self.assertIs(sf_all["matches_outlier_example"], True)

            # Filtering to a seed with no rows clears matches_outlier_example
            sf_empty = structure_factor_data(root_fd, "outlier-default", seed=42)
            self.assertEqual(sf_empty["rows"], [])
            self.assertIs(sf_empty["matches_outlier_example"], False)

            # Non-default export seed or step clears matches_outlier_example
            sf_alt_seed = structure_factor_data(root_fd, "outlier-alt-seed", condition=0)
            self.assertIs(sf_alt_seed["example_outlier"]["is_outlier"], True)
            self.assertIs(sf_alt_seed["matches_outlier_example"], False)

            sf_alt_step = structure_factor_data(root_fd, "outlier-alt-step", condition=0)
            self.assertIs(sf_alt_step["example_outlier"]["is_outlier"], True)
            self.assertIs(sf_alt_step["matches_outlier_example"], False)

    def test_legacy_lab_bundles_return_none_and_non_lab_unchanged(self) -> None:
        from research_mcp import (
            _directory,
            seed_summary_data,
            structure_factor_data,
            study_conditions_data,
        )

        make_lab_bundle(self.root, "legacy-lab")
        make_rich_lab_bundle(self.root, "rich-no-outlier")
        make_rich_sweep_bundle(self.root, "rich-sweep")

        with _directory(self.root) as root_fd:
            # Minimal legacy lab bundle without conditions in study.json
            leg_conds = study_conditions_data(root_fd, "legacy-lab")
            self.assertIsNone(leg_conds["conditions"][0]["example_outlier"])
            leg_seed = seed_summary_data(root_fd, "legacy-lab", 17, condition=0)
            self.assertIsNone(leg_seed["example_outlier"])
            self.assertIs(leg_seed["is_example_seed"], False)

            # Rich lab bundle with modes.csv and trials but without example_outlier
            rich_conds = study_conditions_data(root_fd, "rich-no-outlier")
            self.assertIsNone(rich_conds["conditions"][0]["example_outlier"])
            rich_sf0 = structure_factor_data(root_fd, "rich-no-outlier", condition=0)
            self.assertIsNone(rich_sf0["example_outlier"])
            self.assertIs(rich_sf0["matches_outlier_example"], False)
            rich_sf_all = structure_factor_data(root_fd, "rich-no-outlier")
            self.assertIsNone(rich_sf_all["example_outlier"])
            self.assertIs(rich_sf_all["matches_outlier_example"], False)
            rich_s17 = seed_summary_data(root_fd, "rich-no-outlier", 17, condition=0)
            self.assertIsNone(rich_s17["example_outlier"])
            self.assertIs(rich_s17["is_example_seed"], True)
            rich_s42 = seed_summary_data(root_fd, "rich-no-outlier", 42, condition=0)
            self.assertIsNone(rich_s42["example_outlier"])
            self.assertIs(rich_s42["is_example_seed"], False)

            # Sweep bundle does not gain lab-only fields
            sw_conds = study_conditions_data(root_fd, "rich-sweep")
            self.assertNotIn("example_outlier", sw_conds["conditions"][0])
            sw_seed = seed_summary_data(root_fd, "rich-sweep", 17, condition=0)
            self.assertNotIn("example_outlier", sw_seed)
            self.assertNotIn("is_example_seed", sw_seed)

    def test_malformed_example_outlier_fails_closed(self) -> None:
        from research_mcp import (
            _directory,
            seed_summary_data,
            structure_factor_data,
            study_conditions_data,
        )

        folder = _make_outlier_lab_bundle(self.root, "bad-outlier")
        study_path = folder / "study.json"
        baseline_doc = json.loads(study_path.read_text(encoding="utf-8"))

        invalid_payloads: list[Any] = [
            "not-a-dict",
            {**baseline_doc["conditions"][0]["example_outlier"], "checked_metrics": -1},
            {**baseline_doc["conditions"][0]["example_outlier"], "checked_metrics": True},
            {**baseline_doc["conditions"][0]["example_outlier"], "threshold": 0.0},
            {**baseline_doc["conditions"][0]["example_outlier"], "threshold": -2.0},
            {**baseline_doc["conditions"][0]["example_outlier"], "threshold": float("nan")},
            {**baseline_doc["conditions"][0]["example_outlier"], "is_outlier": "true"},
            {**baseline_doc["conditions"][0]["example_outlier"], "max_abs_z": float("inf")},
            {**baseline_doc["conditions"][0]["example_outlier"], "max_abs_z": float("nan")},
            {**baseline_doc["conditions"][0]["example_outlier"], "worst_metric": "bad metric!"},
            {**baseline_doc["conditions"][0]["example_outlier"], "per_metric_z": {"bad key!": 1.0}},
            {
                **baseline_doc["conditions"][0]["example_outlier"],
                "per_metric_z": {"distance_sd": float("nan")},
            },
            {**baseline_doc["conditions"][0]["example_outlier"], "per_metric_z": "not-a-dict"},
        ]

        with _directory(self.root) as root_fd:
            for payload in invalid_payloads:
                doc = json.loads(json.dumps(baseline_doc))
                doc["conditions"][0]["example_outlier"] = payload
                # allow_nan=True lets us write NaN/Infinity tokens to verify fail-closed JSON rejection
                study_path.write_text(json.dumps(doc, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    study_conditions_data(root_fd, "bad-outlier")
                with self.assertRaises(ValueError):
                    structure_factor_data(root_fd, "bad-outlier", condition=0)
                with self.assertRaises(ValueError):
                    seed_summary_data(root_fd, "bad-outlier", 17, condition=0)


if __name__ == "__main__":
    unittest.main()
