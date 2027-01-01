"""Unit and schema-drift tests for native hive-study/2 sweep parity in Research MCP adapters."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import _paths  # noqa: F401
from research_mcp import (
    _directory,
    order_curve_data,
    order_summary_data,
    paired_comparison_data,
    seed_summary_data,
    structure_factor_data,
)
from research_mcp_pkg.projections import _project_runtime_overrides, _project_seed_summary
from research_mcp_pkg.provenance import (
    SIM_OVERRIDE_INT_FIELDS,
    SIM_OVERRIDE_NUM_FIELDS,
    SIM_OVERRIDE_STR_FIELDS,
)
from research_mcp_projections import (
    _TOP_LEVEL_PROJECTORS,
    _project_materials_pairs,
    _project_mixing,
    _project_pair_mix,
    _project_trajectory,
)

_RESEARCH_MCP_TESTS_DIR = str(Path(__file__).resolve().parent / "research_mcp")
if _RESEARCH_MCP_TESTS_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_MCP_TESTS_DIR)

from fixtures_parity import (  # noqa: E402
    ANALYTICS_PARAMS,
    SAMPLE_MATERIALS_PAIR,
    SAMPLE_MIXING,
    SAMPLE_SIM_OVERRIDES,
    SAMPLE_TRAJECTORY,
    _build_native_sweep,
    _make_run_doc,
)

__all__ = ["_make_run_doc"]

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rust_struct_fields(rel_path: str, struct_name: str) -> set[str]:
    """Parse ``pub <field>:`` names from a Rust struct definition."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    pattern = re.compile(
        rf"pub(?:\(super\))?\s+struct\s+{re.escape(struct_name)}(?:<[^>]*>)?\s*\{{(.*?)\n\}}",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        raise AssertionError(f"struct {struct_name} not found in {rel_path}")
    return set(re.findall(r"^\s+pub\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:", match.group(1), re.MULTILINE))


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPSweepParityTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_seed_summary_preserves_all_statistics_observables_and_trajectory_provenance(self) -> None:
        traj = {"contact_survival": {"cutoff": 1.6, "species": [0, 1], "stride": 2}}
        sim_with_extra = {**SAMPLE_SIM_OVERRIDES, "untrusted_sim_key": "drop-me"}
        _build_native_sweep(
            self.root,
            "full-sweep",
            include_curves=True,
            with_xyz=True,
            traj_by_run={(0, 17): traj, (0, 42): traj, (1, 17): traj, (1, 42): traj},
            doc_kwargs=dict(
                preset_id="lj-binary",
                sim_overrides=sim_with_extra,
                materials_pairs=[SAMPLE_MATERIALS_PAIR],
                trajectory=SAMPLE_TRAJECTORY,
                mixing=SAMPLE_MIXING,
            ),
        )
        with _directory(self.root) as root_fd:
            res = seed_summary_data(root_fd, "full-sweep", 17, condition=1)
        self.assertNotIn("extra_untrusted", res)
        self.assertNotIn("curves", res)
        self.assertNotIn("config_path", res["provenance"])
        self.assertEqual(res["provenance"]["preset_id"], "lj-binary")
        self.assertEqual(res["provenance"]["analytics_params"], ANALYTICS_PARAMS)
        self.assertEqual(res["provenance"]["overrides"]["sim"], SAMPLE_SIM_OVERRIDES)
        self.assertNotIn("untrusted_sim_key", res["provenance"]["overrides"]["sim"])
        self.assertEqual(
            res["provenance"]["overrides"]["params"],
            {"simulation.count": 32, "simulation.targetVelocity": 1.0},
        )
        self.assertEqual(res["provenance"]["trajectory_analyses"], traj)
        self.assertAlmostEqual(res["wall_seconds"], 0.15)

        stats = res["statistics"]
        expected_stats = set(
            "equilibration_discard msd_fit_skip number_density ensemble canonical_fluctuations "
            "thermo diffusion per_species_diffusion rdf_shells pair_rdf_shells structure_factor_peak".split()
        )
        self.assertTrue(expected_stats.issubset(stats))
        self.assertAlmostEqual(stats["diffusion"]["d"], 0.125)
        self.assertAlmostEqual(stats["rdf_shells"]["coordination"], 11.4)
        self.assertAlmostEqual(stats["structure_factor_peak"]["s"], 2.3)

        expected_top = set(
            "order_parameters order_history structure_factor clusters density_profile "
            "materials materials_pairs bonds msd rdf velocity_histogram mixing trajectory".split()
        )
        self.assertTrue(expected_top.issubset(res))
        self.assertEqual(res["clusters"]["largest_cluster"], 18)
        self.assertEqual(res["bonds"]["total_bonds"], 60)
        self.assertEqual(res["velocity_histogram"]["per_species"]["A"]["count"], 32)
        self.assertEqual(res["materials_pairs"], [SAMPLE_MATERIALS_PAIR])
        self.assertEqual(res["trajectory"], SAMPLE_TRAJECTORY)
        self.assertEqual(res["mixing"], SAMPLE_MIXING)

    def test_seed_summary_backward_compatible_when_optional_fields_absent(self) -> None:
        folder = _build_native_sweep(self.root, "legacy-sweep", include_curves=False, with_xyz=False)
        run_path = folder / "run_c000_s17.json"
        doc = json.loads(run_path.read_text(encoding="utf-8"))
        for key in ("preset_id", "analytics_params", "overrides"):
            doc["provenance"].pop(key, None)
        run_path.write_text(json.dumps(doc), encoding="utf-8")

        with _directory(self.root) as root_fd:
            res = seed_summary_data(root_fd, "legacy-sweep", 17, condition=0)
        self.assertNotIn("config_path", res["provenance"])
        for key in ("preset_id", "analytics_params", "overrides"):
            self.assertNotIn(key, res["provenance"])
        for key in ("materials_pairs", "trajectory", "mixing"):
            self.assertNotIn(key, res)

    def test_native_mixing_triangles_are_validated_before_truncation(self) -> None:
        for n in (23, 256):
            pairs = [{"a": a, "b": b, "contacts": 0} for a in range(n) for b in range(a, n)]
            raw = {**SAMPLE_MIXING, "species_counts": [1] * n, "largest_by_species": [1] * n, "pairs": pairs}
            projected = _project_mixing(raw)
            assert projected is not None
            self.assertEqual(projected["pairs_total"], n * (n + 1) // 2)
            self.assertEqual(len(projected["pairs"]), 256)
            self.assertEqual(len(projected["species_counts"]), n)
            pairs[-1]["b"] = n
            with self.assertRaises(ValueError):
                _project_mixing(raw)
        too_many = [1] * 257
        with self.assertRaises(ValueError):
            _project_mixing({**SAMPLE_MIXING, "species_counts": too_many, "largest_by_species": too_many})

    def test_projectors_reject_oversized_and_mistyped_observables(self) -> None:
        bad_materials_pairs: list[Any] = [
            None,
            {},
            [SAMPLE_MATERIALS_PAIR] * 65,
            [None],
            ["bad"],
            [{**SAMPLE_MATERIALS_PAIR, "species_a_id": "zero"}],
        ]
        for payload in bad_materials_pairs:
            with self.assertRaises(ValueError):
                _project_materials_pairs(payload)

        bad_trajectories: list[Any] = [
            None,
            [],
            {f"a{i}": {"m": 1.0} for i in range(33)},
            {"bad key!": {"m": 1.0}},
            {"ok": []},
            {"ok": {f"m{i}": 1.0 for i in range(65)}},
            {"ok": {"bad/key": 1.0}},
            {"ok": {"m": True}},
            {"ok": {"m": "1.0"}},
            {"ok": {"m": float("nan")}},
            {"ok": {"m": float("inf")}},
        ]
        for payload in bad_trajectories:
            with self.assertRaises(ValueError):
                _project_trajectory(payload)

        bad_mixing: list[Any] = [
            [],
            {**SAMPLE_MIXING, "cutoff": "1.5"},
            {**SAMPLE_MIXING, "contacts": -1},
            {**SAMPLE_MIXING, "domains": True},
            {**SAMPLE_MIXING, "mixing_ratio": float("nan")},
            {**SAMPLE_MIXING, "species_counts": [1] * 65},
            {**SAMPLE_MIXING, "largest_by_species": [1] * 65},
            {**SAMPLE_MIXING, "pairs": [SAMPLE_MIXING["pairs"][0]] * 257},
            {**SAMPLE_MIXING, "pairs": [{**SAMPLE_MIXING["pairs"][0], "fraction": True}]},
            {**SAMPLE_MIXING, "pairs": [{**SAMPLE_MIXING["pairs"][0], "a": -1}]},
        ]
        for payload in bad_mixing:
            with self.assertRaises(ValueError):
                _project_mixing(payload)
        self.assertIsNone(_project_mixing(None))

    def test_projectors_reject_malformed_provenance_preset_id_and_overrides(self) -> None:
        base = _make_run_doc(
            seed=17,
            cond_idx=0,
            params={"simulation.targetVelocity": 0.5},
            include_curves=False,
            trajectory_analyses=None,
            sim_overrides=SAMPLE_SIM_OVERRIDES,
        )
        for bad_preset in (123, "p" * 129, ["lj"]):
            doc = copy.deepcopy(base)
            doc["provenance"]["preset_id"] = bad_preset
            with self.assertRaises(ValueError):
                _project_seed_summary(doc, 17)

        bad_overrides: list[Any] = [
            [],
            {"sim": []},
            {"sim": {"dt": "fast"}},
            {"sim": {"dt": True}},
            {"sim": {"dt": float("nan")}},
            {"sim": {"passes_per_frame": -1}},
            {"sim": {"passes_per_frame": True}},
            {"sim": {"boundary": 1}},
            {"sim": {"boundary": "b" * 33}},
            {"params": []},
            {"params": {f"p{i}": 1.0 for i in range(65)}},
            {"params": {"x" * 129: 1.0}},
            {"params": {"a": "bad"}},
            {"params": {"a": True}},
            {"params": {"a": float("inf")}},
        ]
        for payload in bad_overrides:
            with self.assertRaises(ValueError):
                _project_runtime_overrides(payload)

        cleaned = _project_runtime_overrides(
            {"sim": {"dt": 0.001, "extra": 1}, "params": {"a": 2.0}, "leak": "no"}
        )
        self.assertEqual(cleaned, {"sim": {"dt": 0.001}, "params": {"a": 2.0}})

    def test_rust_exporter_schema_drift_against_seed_summary_allowlist(self) -> None:
        doc = _make_run_doc(
            seed=17,
            cond_idx=0,
            params={"simulation.targetVelocity": 0.5},
            include_curves=True,
            trajectory_analyses={"contact_survival": {"cutoff": 1.6}},
            preset_id="lj-binary",
            sim_overrides=SAMPLE_SIM_OVERRIDES,
            materials_pairs=[SAMPLE_MATERIALS_PAIR],
            trajectory=SAMPLE_TRAJECTORY,
            mixing=SAMPLE_MIXING,
        )
        doc["provenance"]["kinetic_only_pressure_through_step"] = None
        doc["minimization"] = dict(
            converged=True, stuck=False, max_force=1e-4, force_tolerance=1e-3, force_evaluations=12
        )
        projected = _project_seed_summary(doc, 17)

        summary_fields = _rust_struct_fields(
            "crates/hive-analytics/src/pipeline/summary_types.rs", "SummaryReport"
        )
        excluded_summary = {"curves", "name"}
        projected_top = set(projected) | {k for k, _ in _TOP_LEVEL_PROJECTORS}
        self.assertEqual(summary_fields - excluded_summary, projected_top - {"trajectory"})
        self.assertIn("trajectory", dict(_TOP_LEVEL_PROJECTORS))
        self.assertNotIn("curves", projected)

        mixing_fields = _rust_struct_fields(
            "crates/hive-analytics/src/pipeline/summary_types.rs", "SummaryMixing"
        )
        self.assertEqual(mixing_fields, set(_project_mixing(SAMPLE_MIXING) or {}))

        pair_mix_fields = _rust_struct_fields("crates/hive-analytics/src/mixing/mod.rs", "PairMix")
        self.assertEqual(pair_mix_fields, set(_project_pair_mix(SAMPLE_MIXING["pairs"][0])))

        prov_fields = _rust_struct_fields("crates/hive-analytics/src/pipeline/config.rs", "RunProvenance")
        excluded_prov = {"config_path", "selection", "start_frame"}
        self.assertEqual(prov_fields - excluded_prov, set(projected["provenance"]))
        self.assertNotIn("config_path", projected["provenance"])

        overrides_fields = _rust_struct_fields(
            "crates/hive-core/src/config/reflection.rs", "RuntimeOverrides"
        )
        self.assertEqual(overrides_fields, set(projected["provenance"]["overrides"]))

        # SimSettingsOverrides is generated from the two overridable sections of the catalog.
        catalog = (REPO_ROOT / "crates/hive-core/src/config/sim_field.rs").read_text(encoding="utf-8")
        invocation = catalog.split("define_sim_fields!", 1)[1]
        scalar_block = invocation.split("overridable_scalars:", 1)[1].split("]", 1)[0]
        enum_block = invocation.split("enum_overrides:", 1)[1].split("]", 1)[0]
        scalars = dict(re.findall(r"^\s*(\w+):\s*(\w+)\s*=>", scalar_block, re.MULTILINE))
        enums = set(re.findall(r"^\s*(\w+):\s*\w+\s*;", enum_block, re.MULTILINE))
        self.assertEqual(
            scalars,
            {
                **dict.fromkeys(SIM_OVERRIDE_NUM_FIELDS, "f32"),
                **dict.fromkeys(SIM_OVERRIDE_INT_FIELDS, "u32"),
            },
        )
        self.assertEqual(enums, set(SIM_OVERRIDE_STR_FIELDS))

    def test_paired_comparison_flags_trajectory_analyses_mismatches(self) -> None:
        base_ta = {"contact_survival": {"cutoff": 1.6}}
        cand_ta = {"contact_survival": {"cutoff": 2.0}}
        _build_native_sweep(
            self.root,
            "cross-mismatch",
            traj_by_run={(0, 17): base_ta, (0, 42): base_ta, (1, 17): cand_ta, (1, 42): cand_ta},
        )
        _build_native_sweep(
            self.root,
            "within-mismatch",
            traj_by_run={(0, 17): base_ta, (0, 42): cand_ta, (1, 17): base_ta, (1, 42): base_ta},
        )
        _build_native_sweep(
            self.root,
            "empty-vs-absent",
            traj_by_run={(0, 17): {}, (0, 42): None, (1, 17): {}, (1, 42): None},
        )
        with _directory(self.root) as root_fd:
            cross = paired_comparison_data(
                root_fd, "cross-mismatch", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertTrue(cross["caveats"]["analytics_params_mismatch"])
            self.assertEqual(cross["caveats"]["analytics_params_mismatch_count"], 2)
            self.assertEqual(cross["caveats"]["analytics_params_mismatch_seeds"], [17, 42])
            self.assertEqual(len(cross["caveats"]["flagged_runs"]), 2)
            self.assertTrue(
                all("analytics_params_mismatch" in r["reasons"] for r in cross["caveats"]["flagged_runs"])
            )

            within = paired_comparison_data(
                root_fd, "within-mismatch", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertTrue(within["caveats"]["analytics_params_mismatch"])
            self.assertEqual(within["caveats"]["analytics_params_mismatch_count"], 1)
            self.assertEqual(within["caveats"]["analytics_params_mismatch_seeds"], [42])

            empty = paired_comparison_data(
                root_fd, "empty-vs-absent", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertFalse(empty["caveats"]["analytics_params_mismatch"])
            self.assertEqual(empty["caveats"]["analytics_params_mismatch_count"], 0)

    def test_order_summary_order_curve_and_structure_factor_default_sweep(self) -> None:
        _build_native_sweep(self.root, "default-sweep", include_curves=False, with_xyz=True)
        with _directory(self.root) as root_fd:
            os0 = order_summary_data(root_fd, "default-sweep")
            self.assertEqual(os0["status"], "available")
            self.assertEqual(os0["condition"], 0)
            self.assertEqual(os0["dimensions"], 3)
            self.assertIn("order_parameters.q6_global", os0["observables"])
            self.assertEqual(len(os0["runs"]), 2)

            os1 = order_summary_data(root_fd, "default-sweep", condition=1)
            self.assertEqual(os1["condition"], 1)
            self.assertGreater(
                os1["observables"]["order_parameters.q6_global"]["mean"],
                os0["observables"]["order_parameters.q6_global"]["mean"],
            )

            oc = order_curve_data(root_fd, "default-sweep", 17, condition=1)
            self.assertEqual(oc["status"], "available")
            self.assertFalse(oc["curves_available"])
            self.assertEqual(oc["metric"], "q6")
            self.assertEqual(oc["samples_recorded"], 5)
            self.assertIsNotNone(oc["latest"])
            self.assertEqual(oc["rows"], [])

            sf = structure_factor_data(root_fd, "default-sweep", seed=17, condition=1)
            self.assertEqual(sf["status"], "available")
            self.assertFalse(sf["curves_available"])
            self.assertEqual(sf["q_points"], 4)
            self.assertAlmostEqual(sf["peak"]["s"], 2.3)
            self.assertEqual(sf["rows"], [])

    def test_order_curve_and_structure_factor_include_curves_pagination(self) -> None:
        _build_native_sweep(self.root, "curves-sweep", include_curves=True, with_xyz=True)
        with _directory(self.root) as root_fd:
            page1 = order_curve_data(root_fd, "curves-sweep", 17, offset=0, limit=2, condition=1)
            self.assertEqual(page1["status"], "available")
            self.assertTrue(page1["curves_available"])
            self.assertEqual(page1["total"], 5)
            self.assertEqual(len(page1["rows"]), 2)
            self.assertEqual(page1["next_offset"], 2)

            page2 = order_curve_data(
                root_fd, "curves-sweep", 17, offset=page1["next_offset"], limit=5, condition=1
            )
            self.assertEqual(len(page2["rows"]), 3)
            self.assertIsNone(page2["next_offset"])

            sf1 = structure_factor_data(root_fd, "curves-sweep", offset=0, limit=2, condition=1)
            self.assertEqual(sf1["status"], "available")
            self.assertTrue(sf1["curves_available"])
            self.assertEqual(sf1["seed"], 17)
            self.assertEqual(sf1["total"], 4)
            self.assertEqual(len(sf1["rows"]), 2)
            self.assertEqual(sf1["next_offset"], 2)
            self.assertAlmostEqual(sf1["peak"]["s"], 2.3)

            sf2 = structure_factor_data(
                root_fd, "curves-sweep", seed=42, offset=sf1["next_offset"], limit=2, condition=1
            )
            self.assertEqual(len(sf2["rows"]), 2)
            self.assertAlmostEqual(sf2["rows"][0]["q"], 6.28)
            self.assertIsNone(sf2["next_offset"])

    def test_missing_declared_xyz_file_rejected_by_mcp(self) -> None:
        folder = _build_native_sweep(self.root, "missing-xyz", include_curves=False, with_xyz=True)
        (folder / "run_c000_s17.xyz.gz").unlink()
        with _directory(self.root) as root_fd:
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "missing-xyz", 17, condition=0)


if __name__ == "__main__":
    unittest.main()
