"""Unit and MCP stdio tests for v0.18.1 reliability caveat_filter keys in study_conditions."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
_TESTS_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
for _entry in (_TESTS_PYTHON_DIR, _HERE):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import _paths  # noqa: E402
from fixtures import make_lab_bundle, make_rich_sweep_bundle, make_rich_v1_bundle  # noqa: E402
from research_mcp import _directory, study_conditions_data  # noqa: E402
from research_mcp_pkg.io import QueryValidationError  # noqa: E402
from research_mcp_pkg.projections import RELIABILITY_COUNTS  # noqa: E402
from research_mcp_pkg.query import (  # noqa: E402
    LEGACY_CAVEAT_FLAGS,
    RELIABILITY_CAVEAT_FLAGS,
    VALID_CAVEAT_FLAGS,
    _matches_caveat_filter,
    _validate_caveat_filter,
)


def _make_reliability_sweep(root: Path, name: str) -> Path:
    folder = make_rich_sweep_bundle(root, name)
    summary = json.loads((folder / "sweep_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    base_cond = summary["conditions"][0]
    base_mcond = manifest["conditions"][0]
    seeds = manifest["seeds"]
    base_runs = {s: json.loads((folder / f"run_c000_s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    # Condition specs: (idx, temperature, canonical, drift, extra_reliability_caveats)
    specs: list[tuple[int, float, bool, bool, dict[str, Any]]] = [
        (0, 1.0, True, False, {}),
        (
            1,
            2.0,
            True,
            False,
            {
                "unstable_runs": 2,
                "temperature_off_target_runs": 2,
                "unconverged_observables": ["potential", "pressure"],
            },
        ),
        (2, 3.0, False, False, {"temperature_off_target_runs": 1}),
        (3, 4.0, True, False, {"drift_untested_runs": 1}),
        (4, 5.0, True, True, {"unconverged_observables": ["temperature"]}),
    ]
    summary_conds = []
    manifest_conds = []
    for idx, temp, canonical, drift, extra_cav in specs:
        cav = {
            **base_cond["caveats"],
            "canonical_fluctuations": canonical,
            "any_drift_significant": drift,
            **extra_cav,
        }
        params = {"temperature": temp}
        summary_conds.append(
            dict(
                condition_index=idx,
                params=params,
                n_seeds=len(seeds),
                caveats=cav,
                observables=base_cond["observables"],
            )
        )
        run_files = [f"run_c{idx:03}_s{s}.json" for s in seeds]
        for s, rname in zip(seeds, run_files, strict=True):
            if not (folder / rname).exists():
                (folder / rname).write_text(json.dumps(base_runs[s]), encoding="utf-8")
        manifest_conds.append(dict(base_mcond, condition_index=idx, params=params, run_files=run_files))
    summary["conditions"] = summary_conds
    manifest["conditions"] = manifest_conds
    manifest["parameter_axes"] = [{"path": "temperature", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}]
    (folder / "sweep_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ReliabilityCaveatFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        _make_reliability_sweep(self.root, "sweep-health")
        make_lab_bundle(self.root, "lab-01")
        make_rich_v1_bundle(self.root, "research-01")

    def test_flag_sets_and_projection_export(self) -> None:
        self.assertEqual(
            RELIABILITY_COUNTS,
            ("unstable_runs", "temperature_off_target_runs", "drift_untested_runs"),
        )
        self.assertEqual(LEGACY_CAVEAT_FLAGS, frozenset({"canonical_fluctuations", "any_drift_significant"}))
        self.assertEqual(
            RELIABILITY_CAVEAT_FLAGS,
            frozenset(
                {
                    "unstable_runs",
                    "temperature_off_target_runs",
                    "drift_untested_runs",
                    "unconverged_observables",
                }
            ),
        )
        self.assertEqual(VALID_CAVEAT_FLAGS, LEGACY_CAVEAT_FLAGS | RELIABILITY_CAVEAT_FLAGS)

    def test_true_and_false_filters_for_all_reliability_keys(self) -> None:
        expected_true = {
            "unstable_runs": [1],
            "temperature_off_target_runs": [1, 2],
            "drift_untested_runs": [3],
            "unconverged_observables": [1, 4],
        }
        all_indices = {0, 1, 2, 3, 4}
        with _directory(self.root) as root_fd:
            # Healthy condition 0 keeps reliability keys omitted on output.
            healthy_only = study_conditions_data(root_fd, "sweep-health", limit=1)
            cond0_cav = healthy_only["conditions"][0]["caveats"]
            for key in RELIABILITY_CAVEAT_FLAGS:
                self.assertNotIn(key, cond0_cav)

            for key, true_indices in expected_true.items():
                res_true = study_conditions_data(root_fd, "sweep-health", caveat_filter={key: True})
                self.assertEqual(
                    [c["condition_index"] for c in res_true["conditions"]],
                    true_indices,
                    f"{key}=True mismatch",
                )
                self.assertEqual(res_true["matched_conditions"], len(true_indices))

                false_indices = sorted(all_indices - set(true_indices))
                res_false = study_conditions_data(root_fd, "sweep-health", caveat_filter={key: False})
                self.assertEqual(
                    [c["condition_index"] for c in res_false["conditions"]],
                    false_indices,
                    f"{key}=False mismatch",
                )
                self.assertEqual(res_false["matched_conditions"], len(false_indices))

    def test_combined_legacy_and_reliability_filters(self) -> None:
        with _directory(self.root) as root_fd:
            # Legacy-only clean filter still lets exploding condition 1 and drift-untested condition 3 through.
            legacy_clean = study_conditions_data(
                root_fd,
                "sweep-health",
                caveat_filter={"canonical_fluctuations": True, "any_drift_significant": False},
            )
            self.assertEqual([c["condition_index"] for c in legacy_clean["conditions"]], [0, 1, 3])

            # Full clean gate excludes exploding, off-target, drift-untested, and unconverged conditions.
            full_clean = study_conditions_data(
                root_fd,
                "sweep-health",
                caveat_filter={
                    "canonical_fluctuations": True,
                    "any_drift_significant": False,
                    "unstable_runs": False,
                    "temperature_off_target_runs": False,
                    "drift_untested_runs": False,
                    "unconverged_observables": False,
                },
            )
            self.assertEqual([c["condition_index"] for c in full_clean["conditions"]], [0])
            self.assertEqual(full_clean["matched_conditions"], 1)

            # Combined reliability + legacy filter.
            drift_unconverged = study_conditions_data(
                root_fd,
                "sweep-health",
                caveat_filter={
                    "any_drift_significant": True,
                    "unconverged_observables": True,
                    "unstable_runs": False,
                },
            )
            self.assertEqual([c["condition_index"] for c in drift_unconverged["conditions"]], [4])

            # Bundles without condition-level caveats dict (lab, research) never match caveat_filter.
            for study_name in ("lab-01", "research-01"):
                res = study_conditions_data(root_fd, study_name, caveat_filter={"unstable_runs": False})
                self.assertEqual(res["matched_conditions"], 0)
                self.assertEqual(res["conditions"], [])

    def test_validation_rejects_non_booleans_unknown_keys_and_extra_entries(self) -> None:
        bad_filters: list[Any] = [
            {"unstable_runs": 1},
            {"unstable_runs": 0},
            {"temperature_off_target_runs": "true"},
            {"drift_untested_runs": None},
            {"unconverged_observables": []},
            {"unconverged_observables": ["potential"]},
            {"unknown_flag": False},
            {**dict.fromkeys(VALID_CAVEAT_FLAGS, False), "extra": False},
        ]
        for bad in bad_filters:
            with self.assertRaises(QueryValidationError):
                _validate_caveat_filter(bad)

    def test_matches_caveat_filter_edge_cases(self) -> None:
        # Missing or non-dict caveats must not match even for False.
        self.assertFalse(_matches_caveat_filter({}, {"unstable_runs": False}))
        self.assertFalse(_matches_caveat_filter({"caveats": None}, {"unconverged_observables": False}))

        # Explicit zero counts and empty lists match False and not True.
        explicit_zero = {
            "caveats": {
                "canonical_fluctuations": True,
                "any_drift_significant": False,
                "unstable_runs": 0,
                "temperature_off_target_runs": 0,
                "drift_untested_runs": 0,
                "unconverged_observables": [],
            }
        }
        for key in RELIABILITY_CAVEAT_FLAGS:
            self.assertTrue(_matches_caveat_filter(explicit_zero, {key: False}))
            self.assertFalse(_matches_caveat_filter(explicit_zero, {key: True}))

        # Invalid types fail closed (non-match for both True and False).
        invalid_cases: list[tuple[str, Any]] = [
            ("unstable_runs", True),
            ("unstable_runs", False),
            ("unstable_runs", -1),
            ("unstable_runs", 1.5),
            ("unstable_runs", "2"),
            ("temperature_off_target_runs", None),
            ("drift_untested_runs", [1]),
            ("unconverged_observables", "potential"),
            ("unconverged_observables", 1),
            ("unconverged_observables", True),
            ("unconverged_observables", None),
        ]
        for flag, bad_val in invalid_cases:
            cond = {"caveats": {flag: bad_val}}
            self.assertFalse(_matches_caveat_filter(cond, {flag: True}), (flag, bad_val, True))
            self.assertFalse(_matches_caveat_filter(cond, {flag: False}), (flag, bad_val, False))

    @unittest.skipUnless(find_spec("mcp"), "requires mcp SDK")
    def test_mcp_stdio_study_conditions_reliability_caveat_filter(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import TextContent

        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise() -> None:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()

                    async def call(name: str, **args: Any) -> Any:
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        block = result.content[0]
                        assert isinstance(block, TextContent)
                        return json.loads(block.text)

                    clean = await call(
                        "study_conditions",
                        study="sweep-health",
                        caveat_filter={
                            "canonical_fluctuations": True,
                            "any_drift_significant": False,
                            "unstable_runs": False,
                            "temperature_off_target_runs": False,
                            "drift_untested_runs": False,
                            "unconverged_observables": False,
                        },
                    )
                    self.assertEqual(clean["matched_conditions"], 1)
                    self.assertEqual([c["condition_index"] for c in clean["conditions"]], [0])

                    exploding = await call(
                        "study_conditions",
                        study="sweep-health",
                        caveat_filter={"unstable_runs": True, "unconverged_observables": True},
                    )
                    self.assertEqual(exploding["matched_conditions"], 1)
                    self.assertEqual([c["condition_index"] for c in exploding["conditions"]], [1])

                    bad_val = await session.call_tool(
                        "study_conditions",
                        {"study": "sweep-health", "caveat_filter": {"unconverged_observables": []}},
                    )
                    self.assertTrue(bad_val.isError)

                    bad_key = await session.call_tool(
                        "study_conditions",
                        {"study": "sweep-health", "caveat_filter": {"unknown_flag": True}},
                    )
                    self.assertTrue(bad_key.isError)

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
