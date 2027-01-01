"""Unit tests for float32-tolerant param_filters matching and parameter key validation."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_HERE = str(Path(__file__).resolve().parent)
_TESTS_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
for _entry in (_TESTS_PYTHON_DIR, _HERE):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import _paths  # noqa: E402, F401
from fixtures import make_rich_lab_bundle, make_rich_sweep_bundle, make_rich_v1_bundle  # noqa: E402
from research_mcp import _directory, study_conditions_data  # noqa: E402
from research_mcp_pkg.io import QueryValidationError  # noqa: E402


def _make_f32_sweep(root: Path, name: str) -> Path:
    folder = make_rich_sweep_bundle(root, name)
    summary = json.loads((folder / "sweep_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    base_cond = summary["conditions"][0]
    base_mcond = manifest["conditions"][0]
    seeds = manifest["seeds"]
    base_runs = {s: json.loads((folder / f"run_c000_s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    # Values widened from f32 to f64 as emitted by native Rust sweep exporters.
    param_rows = [
        (0, {"dt": 0.004000000189989805, "bias": 0.0}),
        (1, {"dt": 0.004999999888241291, "bias": 1e-10}),
    ]
    summary_conds = []
    manifest_conds = []
    for idx, params in param_rows:
        run_files = [f"run_c{idx:03}_s{s}.json" for s in seeds]
        for s, rname in zip(seeds, run_files, strict=True):
            if not (folder / rname).exists():
                (folder / rname).write_text(json.dumps(base_runs[s]), encoding="utf-8")
        summary_conds.append({**base_cond, "condition_index": idx, "params": params})
        manifest_conds.append(
            {**base_mcond, "condition_index": idx, "params": params, "run_files": run_files}
        )
    summary["conditions"] = summary_conds
    manifest["conditions"] = manifest_conds
    manifest["parameter_axes"] = [
        {"path": "dt", "values": [0.004000000189989805, 0.004999999888241291]},
        {"path": "bias", "values": [0.0, 1e-10]},
    ]
    (folder / "sweep_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _make_f32_lab(root: Path, name: str) -> Path:
    folder = make_rich_lab_bundle(root, name)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    # Values widened from f32 to f64 via `as f64` in lab/export.rs.
    manifest["conditions"] = [
        {"condition_index": 0, "params": {"strain": 0.10000000149011612}},
        {"condition_index": 1, "params": {"strain": 0.20000000298023224}},
    ]
    manifest["parameter_axes"] = [
        {"path": "strain", "values": [0.10000000149011612, 0.20000000298023224]},
    ]
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPParamFiltersF32Tests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        _make_f32_sweep(self.root, "sweep-f32")
        _make_f32_lab(self.root, "lab-f32")
        make_rich_v1_bundle(self.root, "research-01")

    def test_sweep_f32_exact_and_tight_bounds(self) -> None:
        with _directory(self.root) as root_fd:
            exact_lo = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": 0.004})
            self.assertEqual([c["condition_index"] for c in exact_lo["conditions"]], [0])

            exact_hi = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": 0.005})
            self.assertEqual([c["condition_index"] for c in exact_hi["conditions"]], [1])

            tight_max = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": {"max": 0.004}})
            self.assertEqual([c["condition_index"] for c in tight_max["conditions"]], [0])

            tight_min = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": {"min": 0.005}})
            self.assertEqual([c["condition_index"] for c in tight_min["conditions"]], [1])

            both = study_conditions_data(
                root_fd, "sweep-f32", param_filters={"dt": {"min": 0.004, "max": 0.005}}
            )
            self.assertEqual([c["condition_index"] for c in both["conditions"]], [0, 1])

            # Zero-centered abs_tol=1e-9 matches 1e-10 against 0.0, while distinct values stay excluded.
            zero_hit = study_conditions_data(root_fd, "sweep-f32", param_filters={"bias": 0.0})
            self.assertEqual([c["condition_index"] for c in zero_hit["conditions"]], [0, 1])

            distinct = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": 0.00401})
            self.assertEqual(distinct["matched_conditions"], 0)

            outside_min = study_conditions_data(root_fd, "sweep-f32", param_filters={"dt": {"min": 0.0051}})
            self.assertEqual(outside_min["matched_conditions"], 0)

    def test_lab_f32_exact_and_tight_bounds(self) -> None:
        with _directory(self.root) as root_fd:
            exact_01 = study_conditions_data(root_fd, "lab-f32", param_filters={"strain": 0.1})
            self.assertEqual([c["condition_index"] for c in exact_01["conditions"]], [0])

            exact_02 = study_conditions_data(root_fd, "lab-f32", param_filters={"strain": 0.2})
            self.assertEqual([c["condition_index"] for c in exact_02["conditions"]], [1])

            tight_point = study_conditions_data(
                root_fd, "lab-f32", param_filters={"strain": {"min": 0.1, "max": 0.1}}
            )
            self.assertEqual([c["condition_index"] for c in tight_point["conditions"]], [0])

            tight_max = study_conditions_data(root_fd, "lab-f32", param_filters={"strain": {"max": 0.2}})
            self.assertEqual([c["condition_index"] for c in tight_max["conditions"]], [0, 1])

            distinct = study_conditions_data(root_fd, "lab-f32", param_filters={"strain": 0.15})
            self.assertEqual(distinct["matched_conditions"], 0)

    def test_unknown_param_filters_key_validation_and_empty_params_compat(self) -> None:
        with _directory(self.root) as root_fd:
            with self.assertRaises(QueryValidationError) as sweep_exc:
                study_conditions_data(root_fd, "sweep-f32", param_filters={"simulation.dt": 0.004})
            self.assertIn("simulation.dt", str(sweep_exc.exception))

            with self.assertRaises(QueryValidationError) as lab_exc:
                study_conditions_data(root_fd, "lab-f32", param_filters={"strain-x": 0.1})
            self.assertIn("strain-x", str(lab_exc.exception))

            # Single-condition research bundles have empty available_params and still return 0 matches.
            res = study_conditions_data(root_fd, "research-01", param_filters={"temperature": 1.0})
            self.assertEqual(res["total_conditions"], 1)
            self.assertEqual(res["matched_conditions"], 0)


if __name__ == "__main__":
    unittest.main()
