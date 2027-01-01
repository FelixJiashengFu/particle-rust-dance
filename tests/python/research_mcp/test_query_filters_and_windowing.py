"""Unit and MCP stdio integration tests for query filters, sorting, windowing, striding, and projection."""

from __future__ import annotations

import asyncio
import json
import math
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
from fixtures import (  # noqa: E402
    make_lab_bundle,
    make_sweep_bundle,
    make_zao_bundle,
)
from fixtures_query import (  # noqa: E402
    make_drift_free_lab,
    make_multi_axis_sweep,
    make_rich_research_with_curves,
    make_three_state_lab,
)
from research_mcp import (  # noqa: E402
    _directory,
    _thermo_curve,
    order_curve_data,
    sampling_diagnostics_data,
    structure_factor_data,
    study_conditions_data,
)
from research_mcp_pkg.io import QueryValidationError  # noqa: E402


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPQueryFiltersAndWindowingTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        make_rich_research_with_curves(self.root, "research-01")
        make_multi_axis_sweep(self.root, "sweep-01")
        make_sweep_bundle(self.root, "sweep-basic")
        make_three_state_lab(self.root, "lab-01")
        make_drift_free_lab(self.root, "lab-drift-free")
        make_lab_bundle(self.root, "lab-legacy")
        make_zao_bundle(self.root, "zao-01")

    def test_study_conditions_sweep_filters_sort_projection_and_power(self) -> None:
        with _directory(self.root) as root_fd:
            unfiltered = study_conditions_data(root_fd, "sweep-01")
            self.assertEqual(unfiltered["total_conditions"], 4)
            self.assertEqual(unfiltered["matched_conditions"], 4)

            res = study_conditions_data(
                root_fd,
                "sweep-01",
                param_filters={"temperature": 1.0, "density": {"min": 0.4, "max": 0.7}},
                caveat_filter={"canonical_fluctuations": True, "any_drift_significant": False},
                observables=["order_parameters.q6_global"],
                sort_by="order_parameters.q6_global",
                sort_order="desc",
            )
            self.assertEqual(res["total_conditions"], 4)
            self.assertEqual(res["matched_conditions"], 2)
            self.assertEqual([c["condition_index"] for c in res["conditions"]], [3, 0])
            self.assertEqual(list(res["conditions"][0]["observables"].keys()), ["order_parameters.q6_global"])
            self.assertEqual(res["power"], unfiltered["power"])
            self.assertIsNone(res["next_offset"])

            by_param = study_conditions_data(
                root_fd, "sweep-01", sort_by="param:density", sort_order="asc", limit=2
            )
            self.assertEqual([c["condition_index"] for c in by_param["conditions"]], [0, 2])
            self.assertEqual(by_param["next_offset"], 2)

    def test_study_conditions_lab_equilibration_null_sort_and_collapse_reason(self) -> None:
        with _directory(self.root) as root_fd:
            unfiltered = study_conditions_data(root_fd, "lab-01")
            self.assertEqual(unfiltered["total_conditions"], 3)
            self.assertEqual(unfiltered["matched_conditions"], 3)

            eq_only = study_conditions_data(root_fd, "lab-01", equilibration_status="equilibrated")
            self.assertEqual(eq_only["matched_conditions"], 1)
            self.assertEqual([c["condition_index"] for c in eq_only["conditions"]], [0])
            self.assertEqual(eq_only["power"], unfiltered["power"])

            two_states = study_conditions_data(
                root_fd,
                "lab-01",
                equilibration_status=["equilibrated", "inconclusive"],
                observables=["angle_rms_deg"],
                sort_by="angle_rms_deg",
                sort_order="asc",
            )
            self.assertEqual([c["condition_index"] for c in two_states["conditions"]], [0, 1])
            self.assertEqual(list(two_states["conditions"][1]["observables"].keys()), ["angle_rms_deg"])
            self.assertEqual(
                two_states["conditions"][1]["observables"]["angle_rms_deg"]["collapse_reason"],
                "insufficient_valid_seeds",
            )

            # None must stay last in BOTH asc and desc (never imputed as 0.0, even with negative values).
            asc = study_conditions_data(root_fd, "lab-01", sort_by="angle_rms_deg", sort_order="asc")
            desc = study_conditions_data(root_fd, "lab-01", sort_by="angle_rms_deg", sort_order="desc")
            self.assertEqual([c["condition_index"] for c in asc["conditions"]], [2, 0, 1])
            self.assertEqual([c["condition_index"] for c in desc["conditions"]], [0, 2, 1])

            # Research and ZAO bundles support matched_conditions and param_filters cleanly.
            r_conds = study_conditions_data(root_fd, "research-01", param_filters={"temperature": 1.0})
            self.assertEqual(r_conds["total_conditions"], 1)
            self.assertEqual(r_conds["matched_conditions"], 0)
            z_conds = study_conditions_data(root_fd, "zao-01")
            self.assertEqual(z_conds["total_conditions"], 0)
            self.assertEqual(z_conds["matched_conditions"], 0)

    def test_study_conditions_lab_drift_caveats_and_filtering(self) -> None:
        with _directory(self.root) as root_fd:
            unfiltered = study_conditions_data(root_fd, "lab-01")
            conds = unfiltered["conditions"]
            self.assertEqual(conds[0]["caveats"], {"any_drift_significant": False, "runs_with_drift": 0})
            self.assertEqual(conds[1]["caveats"], {"any_drift_significant": True, "runs_with_drift": 1})
            # Seed 17 drifts in both temperature and potential_per_site -> counted once.
            self.assertEqual(conds[2]["caveats"], {"any_drift_significant": True, "runs_with_drift": 1})
            for cond in conds:
                self.assertNotIn("canonical_fluctuations", cond["caveats"])
                self.assertIn("equilibrated", cond)
                self.assertIn("equilibration_status", cond)
                self.assertIn("equilibration_warnings", cond)

            no_drift = study_conditions_data(
                root_fd, "lab-01", caveat_filter={"any_drift_significant": False}
            )
            self.assertEqual(no_drift["matched_conditions"], 1)
            self.assertEqual([c["condition_index"] for c in no_drift["conditions"]], [0])

            with_drift = study_conditions_data(
                root_fd, "lab-01", caveat_filter={"any_drift_significant": True}
            )
            self.assertEqual(with_drift["matched_conditions"], 2)
            self.assertEqual([c["condition_index"] for c in with_drift["conditions"]], [1, 2])

            # 2-condition drift-free lab bundle matches 2/2 for False and 0/2 for True.
            df_false = study_conditions_data(
                root_fd, "lab-drift-free", caveat_filter={"any_drift_significant": False}
            )
            self.assertEqual(df_false["total_conditions"], 2)
            self.assertEqual(df_false["matched_conditions"], 2)
            df_true = study_conditions_data(
                root_fd, "lab-drift-free", caveat_filter={"any_drift_significant": True}
            )
            self.assertEqual(df_true["total_conditions"], 2)
            self.assertEqual(df_true["matched_conditions"], 0)

            legacy = study_conditions_data(root_fd, "lab-legacy")
            self.assertTrue(all(c["caveats"] is None for c in legacy["conditions"]))

    def test_thermo_and_order_curve_windowing_stride_columns_and_t0_jump(self) -> None:
        with _directory(self.root) as root_fd:
            diag = sampling_diagnostics_data(root_fd, "research-01")
            t0_step = diag["runs"][0]["t0_step"]
            self.assertEqual(t0_step, 40)

            tc = _thermo_curve(
                root_fd,
                "research-01",
                17,
                0,
                50,
                min_step=t0_step,
                stride=2,
                columns=["step", "time", "temperature"],
            )
            self.assertEqual(tc["total_rows"], 26)
            self.assertGreater(tc["matched_rows"], 0)
            self.assertEqual(tc["matched_rows"], len(tc["rows"]))
            self.assertTrue(all(r["step"] >= t0_step for r in tc["rows"]))
            self.assertEqual(set(tc["rows"][0].keys()), {"step", "time", "temperature"})
            self.assertEqual(tc["rows"][1]["step"] - tc["rows"][0]["step"], 8)

            oc = order_curve_data(
                root_fd,
                "research-01",
                17,
                min_step=20,
                max_step=80,
                stride=2,
                columns=["step", "mean_q6"],
            )
            self.assertEqual(oc["total_rows"], 6)
            self.assertEqual(oc["matched_rows"], 2)
            self.assertEqual([r["step"] for r in oc["rows"]], [20, 60])
            self.assertEqual(set(oc["rows"][0].keys()), {"step", "mean_q6"})

            # Lab thermo_curve (samples.csv)
            lab_tc = _thermo_curve(
                root_fd, "lab-01", 17, 0, 10, condition=0, min_step=20, columns=["step", "time"]
            )
            self.assertEqual(lab_tc["total_rows"], 2)
            self.assertEqual(lab_tc["matched_rows"], 1)
            self.assertEqual(lab_tc["rows"], [{"step": 20, "time": 0.2}])

            # Sweep order_curve (curves.order_history)
            sw_oc = order_curve_data(
                root_fd,
                "sweep-01",
                17,
                condition=0,
                min_time=0.2,
                max_time=0.5,
                stride=2,
                columns=["time", "value"],
            )
            self.assertEqual(sw_oc["total_rows"], 5)
            self.assertEqual(sw_oc["matched_rows"], 2)
            self.assertEqual(sw_oc["rows"], [{"time": 0.2, "value": 0.25}, {"time": 0.4, "value": 0.45}])

            # ZAO unavailable curve reports zero counts cleanly.
            zao_tc = _thermo_curve(root_fd, "zao-01", 17, 0, 10)
            self.assertEqual(zao_tc["status"], "unavailable")
            self.assertEqual(zao_tc["total_rows"], 0)
            self.assertEqual(zao_tc["matched_rows"], 0)

    def test_structure_factor_windowing_stride_and_columns_across_kinds(self) -> None:
        with _directory(self.root) as root_fd:
            # Research sk.csv
            r_sf = structure_factor_data(
                root_fd, "research-01", seed=17, min_k=2.0, max_k=6.0, columns=["k_mean", "s_k"]
            )
            self.assertEqual(r_sf["total_rows"], 3)
            self.assertEqual(r_sf["matched_rows"], 2)
            self.assertEqual(set(r_sf["rows"][0].keys()), {"k_mean", "s_k"})
            self.assertTrue(all(2.0 <= r["k_mean"] <= 6.0 for r in r_sf["rows"]))

            # Lab modes.csv: |k| = hypot(kx, ky, kz) + min_step/max_step
            lab_sf = structure_factor_data(
                root_fd,
                "lab-01",
                seed=17,
                condition=0,
                min_k=1.5,
                max_k=5.5,
                min_step=20,
                max_step=20,
                columns=["step", "kx", "ky", "s_k"],
            )
            self.assertEqual(lab_sf["total_rows"], 4)
            self.assertEqual(lab_sf["matched_rows"], 2)
            self.assertEqual([r["s_k"] for r in lab_sf["rows"]], [2.2, 3.3])
            self.assertEqual(set(lab_sf["rows"][0].keys()), {"step", "kx", "ky", "s_k"})

            # Sweep curves.structure_factor
            sw_sf = structure_factor_data(
                root_fd, "sweep-01", seed=17, condition=0, min_k=4.0, max_k=10.0, stride=2, columns=["q", "s"]
            )
            self.assertEqual(sw_sf["total_rows"], 5)
            self.assertEqual(sw_sf["matched_rows"], 2)
            self.assertEqual(sw_sf["rows"], [{"q": 4.0, "s": 1.2}, {"q": 8.0, "s": 1.1}])

    def test_fail_closed_validation(self) -> None:
        with _directory(self.root) as root_fd:
            bad_calls = [
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, min_step=50, max_step=10),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, min_time=math.nan),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, stride=0),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, stride=True),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, columns=["does_not_exist"]),
                lambda: order_curve_data(root_fd, "sweep-01", 17, condition=0, min_step=10),
                lambda: structure_factor_data(root_fd, "research-01", seed=17, min_step=10),
                lambda: structure_factor_data(root_fd, "sweep-01", seed=17, condition=0, min_step=10),
                lambda: structure_factor_data(
                    root_fd, "sweep-01", seed=17, condition=0, min_k=5.0, max_k=1.0
                ),
                lambda: structure_factor_data(root_fd, "sweep-01", seed=17, condition=0, columns=["bogus"]),
                lambda: study_conditions_data(
                    root_fd, "sweep-01", param_filters={"t": {"min": 2.0, "max": 1.0}}
                ),
                lambda: study_conditions_data(root_fd, "sweep-01", param_filters={"t": math.inf}),
                lambda: study_conditions_data(
                    root_fd, "sweep-01", param_filters={f"p{i}": 1.0 for i in range(40)}
                ),
                lambda: study_conditions_data(root_fd, "sweep-01", param_filters={"simulation.dt": 0.004}),
                lambda: study_conditions_data(root_fd, "lab-01", param_filters={"strain-x": 0.1}),
                lambda: study_conditions_data(root_fd, "lab-01", equilibration_status="maybe"),
                lambda: study_conditions_data(root_fd, "sweep-01", caveat_filter={"unknown_flag": True}),
                lambda: study_conditions_data(root_fd, "sweep-01", caveat_filter={"unstable_runs": 1}),  # type: ignore[dict-item]
                lambda: study_conditions_data(
                    root_fd,
                    "sweep-01",
                    caveat_filter={"unconverged_observables": []},  # type: ignore[dict-item]
                ),
                lambda: study_conditions_data(root_fd, "sweep-01", observables=["no_such_metric"]),
                lambda: study_conditions_data(root_fd, "sweep-01", sort_by="no_such_field"),
                lambda: study_conditions_data(root_fd, "sweep-01", sort_order="sideways"),
            ]
            for fn in bad_calls:
                with self.assertRaises(ValueError):
                    fn()

            cross_kind_cases: list[tuple[Any, str, str]] = [
                (
                    lambda: study_conditions_data(root_fd, "sweep-01", equilibration_status="equilibrated"),
                    "sweep",
                    "equilibration_status",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd,
                        "sweep-01",
                        equilibration_status=["equilibrated", "inconclusive", "not_equilibrated"],
                    ),
                    "sweep",
                    "equilibration_status",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd, "research-01", equilibration_status="equilibrated"
                    ),
                    "research",
                    "equilibration_status",
                ),
                (
                    lambda: study_conditions_data(root_fd, "zao-01", equilibration_status="equilibrated"),
                    "zao",
                    "equilibration_status",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd, "research-01", caveat_filter={"any_drift_significant": False}
                    ),
                    "research",
                    "caveat_filter",
                ),
                (
                    lambda: study_conditions_data(root_fd, "research-01", caveat_filter={}),
                    "research",
                    "caveat_filter",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd, "zao-01", caveat_filter={"any_drift_significant": False}
                    ),
                    "zao",
                    "caveat_filter",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd, "lab-01", caveat_filter={"canonical_fluctuations": True}
                    ),
                    "lab",
                    "canonical_fluctuations",
                ),
                (
                    lambda: study_conditions_data(
                        root_fd, "lab-legacy", caveat_filter={"any_drift_significant": False}
                    ),
                    "lab",
                    "caveat_filter",
                ),
            ]
            for fn, expected_kind, expected_filter in cross_kind_cases:
                with self.assertRaises(QueryValidationError) as ctx:
                    fn()
                msg = str(ctx.exception)
                self.assertIn(expected_kind, msg)
                self.assertIn(expected_filter, msg)

    @unittest.skipUnless(find_spec("mcp"), "requires mcp SDK")
    def test_mcp_stdio_session_query_filters_and_windowing(self) -> None:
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

                    conds = await call(
                        "study_conditions",
                        study="sweep-01",
                        param_filters={"temperature": 1.0},
                        caveat_filter={"any_drift_significant": False, "unstable_runs": False},
                        observables=["order_parameters.q6_global"],
                        sort_by="order_parameters.q6_global",
                        sort_order="desc",
                    )
                    self.assertEqual(conds["matched_conditions"], 2)
                    self.assertEqual([c["condition_index"] for c in conds["conditions"]], [3, 0])

                    tc = await call(
                        "thermo_curve",
                        study="research-01",
                        seed=17,
                        min_step=40,
                        stride=3,
                        columns=["step", "temperature"],
                    )
                    self.assertEqual(tc["total_rows"], 26)
                    self.assertEqual(tc["matched_rows"], len(tc["rows"]))
                    self.assertEqual(set(tc["rows"][0].keys()), {"step", "temperature"})

                    sf = await call(
                        "structure_factor",
                        study="lab-01",
                        seed=17,
                        condition=0,
                        min_k=1.5,
                        max_k=5.5,
                        min_step=20,
                        columns=["step", "s_k"],
                    )
                    self.assertEqual(sf["total_rows"], 4)
                    self.assertEqual(sf["matched_rows"], 2)
                    self.assertEqual([r["s_k"] for r in sf["rows"]], [2.2, 3.3])

                    bad = await session.call_tool(
                        "thermo_curve", {"study": "research-01", "seed": 17, "stride": 0}
                    )
                    self.assertTrue(bad.isError)

                    lab_no_drift = await call(
                        "study_conditions",
                        study="lab-01",
                        caveat_filter={"any_drift_significant": False},
                    )
                    self.assertEqual(lab_no_drift["matched_conditions"], 1)
                    self.assertEqual([c["condition_index"] for c in lab_no_drift["conditions"]], [0])
                    self.assertEqual(
                        lab_no_drift["conditions"][0]["caveats"],
                        {"any_drift_significant": False, "runs_with_drift": 0},
                    )

                    df_lab = await call(
                        "study_conditions",
                        study="lab-drift-free",
                        caveat_filter={"any_drift_significant": False},
                    )
                    self.assertEqual(df_lab["matched_conditions"], 2)

                    for bad_args, expected_kind, expected_filter in (
                        (
                            {"study": "sweep-01", "equilibration_status": "equilibrated"},
                            "sweep",
                            "equilibration_status",
                        ),
                        (
                            {"study": "lab-01", "caveat_filter": {"canonical_fluctuations": True}},
                            "lab",
                            "canonical_fluctuations",
                        ),
                        (
                            {"study": "lab-legacy", "caveat_filter": {"any_drift_significant": False}},
                            "lab",
                            "caveat_filter",
                        ),
                        (
                            {"study": "research-01", "caveat_filter": {"any_drift_significant": False}},
                            "research",
                            "caveat_filter",
                        ),
                        (
                            {"study": "zao-01", "equilibration_status": "equilibrated"},
                            "zao",
                            "equilibration_status",
                        ),
                    ):
                        err = await session.call_tool("study_conditions", bad_args)
                        self.assertTrue(err.isError)
                        err_text = "".join(b.text for b in err.content if isinstance(b, TextContent))
                        self.assertIn(expected_kind, err_text)
                        self.assertIn(expected_filter, err_text)

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
