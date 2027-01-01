"""Tests for paired metric extraction, METRIC_RE # suffixes, and Rust/Python parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _paths  # noqa: E402, F401
from research_mcp_lab import METRIC_RE as LAB_METRIC_RE  # noqa: E402
from research_mcp_pkg.io import METRIC_RE as IO_METRIC_RE  # noqa: E402
from research_mcp_pkg.io import QueryValidationError, UnavailableStudyError  # noqa: E402
from research_mcp_pkg.paired import _extract_metric, extract_numeric_observables  # noqa: E402
from research_mcp_pkg.stats import _validate_paired_metrics  # noqa: E402


def _make_pair_rich_run(seed: int, cond_idx: int, params: dict[str, float]) -> dict[str, Any]:
    offset = cond_idx * 1.5 + seed * 0.01
    return {
        "schema_version": "2.0.0",
        "backend": "cpu",
        "step": 20,
        "provenance": {
            "seed": seed,
            "overrides": {"params": {"simulation.count": 32, **params}},
        },
        "caveats": {
            "canonical_fluctuations": True,
            "non_canonical_reason": None,
            "drift_significant": {
                "temperature": False,
                "kinetic": False,
                "potential": False,
                "total": False,
                "pressure": False,
            },
            "omitted_reason": None,
            "omitted_observables": [],
        },
        "thermodynamics": {
            "temperature": 1.0 + offset,
            "conserved_energy": {
                "initial": 100.0,
                "largest_change_per_particle": 0.002 + offset * 0.01,
            },
            "per_species_counts": [16, 16],
            "nan_value": float("nan"),
            "inf_value": float("inf"),
            "flag_bool": True,
        },
        "density_profile": {"axis": 0, "bins": 16, "species_count": 2, "segregation": 0.3 + offset * 0.05},
        "order_history": {"samples_recorded": 10, "latest": {"time": 1.0, "value": 0.55 + offset * 0.02}},
        "statistics": {"equilibration_discard": 0.2, "msd_fit_skip": 0.3, "number_density": 0.8 + offset},
        "bonds": {
            "total_bonds": 192 + offset * 2.0,
            "mean_length": 1.61 + offset * 0.01,
            "std_length": None,
            "per_pair": [
                {
                    "pair": "C-C",
                    "count": 48 + offset,
                    "mean_length": 1.42 + offset * 0.01,
                    "min_length": 1.38,
                    "max_length": 1.46,
                    "std_length": 0.02,
                },
                {
                    "pair": "Pb-Br",
                    "count": 192 + offset * 4.0,
                    "mean_length": 1.61 + offset * 0.02,
                },
                {
                    "pair": "Pb-Br",
                    "count": 12 + offset * 2.0,
                    "mean_length": 1.85 + offset * 0.03,
                },
                {
                    "pair": "  ",
                    "count": 5 + offset,
                    "mean_length": 2.10 + offset * 0.01,
                },
            ],
        },
        "materials_pairs": [
            {
                "species_a_id": 0,
                "species_b_id": 1,
                "species_a": 0,
                "species_b": 1,
                "species_a_name": "Cs",
                "species_b_name": "Pb",
                "cutoff": 3.0,
                "axis": 0,
                "bins": 40,
                "axis_min": 0.0,
                "axis_length": 12.8,
                "pair_count": 320 + offset * 8.0,
                "coordination_a": 5.0 + offset * 0.1,
                "overlap": 0.85,
            },
            {
                "species_a_id": 0,
                "species_b_id": 1,
                "species_a_name": "Cs",
                "species_b_name": "Pb",
                "cutoff": 4.0,
                "pair_count": 512 + offset * 12.0,
                "overlap": None,
            },
            {
                "species_a_id": 1,
                "species_b_id": 2,
                "species_a_name": "",
                "species_b_name": "   ",
                "pair_count": 384 + offset * 6.0,
            },
            {
                "species_a": 0,
                "species_b": 2,
                "pair_count": 768 + offset * 5.0,
            },
            {
                "species_a_name": "Cs",
                "pair_count": 25 + offset,
            },
            {
                "species_b_name": "Br",
                "pair_count": 30 + offset,
            },
            {
                "pair_count": 10 + offset,
            },
        ],
        "ignored_section": {"value": 99.0},
    }


def _build_pair_sweep_bundle(root: Path, name: str) -> Path:
    seeds = [17, 42, 73]
    folder = root / name
    folder.mkdir()
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, vel in enumerate((0.5, 1.0)):
        params = {"simulation.targetVelocity": vel}
        run_files = []
        thermo_files = []
        obs_by_key: dict[str, list[float]] = {}
        for seed in seeds:
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            run_files.append(rfile)
            thermo_files.append(tfile)
            doc = _make_pair_rich_run(seed, idx, params)
            # Remove non-finite floats before writing valid JSON on disk.
            doc["thermodynamics"].pop("nan_value")
            doc["thermodynamics"].pop("inf_value")
            (folder / rfile).write_text(json.dumps(doc), encoding="utf-8")
            (folder / tfile).write_text("step,time,temperature\n0,0,1.0\n", encoding="utf-8")
            for k, v in extract_numeric_observables(doc).items():
                obs_by_key.setdefault(k, []).append(v)
            runs.append(dict(condition_index=idx, seed=seed, file=rfile, thermo_file=tfile))
        advertised = {
            k: {
                "n": len(vals),
                "mean": sum(vals) / len(vals),
                "std": 0.1,
                "sem": 0.05,
                "min": min(vals),
                "max": max(vals),
            }
            for k, vals in sorted(obs_by_key.items())
        }
        conditions_summary.append(
            dict(condition_index=idx, params=params, n_seeds=len(seeds), observables=advertised)
        )
        conditions_manifest.append(
            dict(condition_index=idx, params=params, run_files=run_files, thermo_files=thermo_files)
        )
    summary_doc = dict(
        name=name,
        backend="cpu",
        steps=20,
        seeds=seeds,
        fixed_overrides={"simulation.count": 32},
        axes=[{"path": "simulation.targetVelocity", "values": [0.5, 1.0]}],
        total_runs=len(runs),
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,3\n1,3\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest_doc = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name=name,
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.22.1",
        parameter_axes=[{"path": "simulation.targetVelocity", "values": [0.5, 1.0]}],
        conditions=conditions_manifest,
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics={"status": "unavailable", "file": None},
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest_doc), encoding="utf-8")
    return folder


class PairedMetricExtractionUnitTests(unittest.TestCase):
    def test_metric_regex_and_validation_allow_dedup_hash_suffixes(self) -> None:
        self.assertEqual(IO_METRIC_RE.pattern, LAB_METRIC_RE.pattern)
        valid = [
            "bonds.per_pair.Pb-Br.count",
            "bonds.per_pair.Pb-Br#2.count",
            "materials_pairs.Cs-Pb.pair_count",
            "materials_pairs.Cs-Pb#2.pair_count",
            "bonds.per_pair.C-C.mean_length",
            "a" * 128,
        ]
        self.assertEqual(_validate_paired_metrics(None, valid), valid)
        for bad in ("", "a" * 129, "bonds.per_pair.C-C.count\n", "../secret", "a b", "a/b"):
            with self.assertRaisesRegex(ValueError, "invalid metric name", msg=bad):
                _validate_paired_metrics(bad, None)

    def test_extract_numeric_observables_matches_rust_rules(self) -> None:
        doc = _make_pair_rich_run(seed=17, cond_idx=0, params={"simulation.targetVelocity": 0.5})
        obs = extract_numeric_observables(doc)

        # Pair-resolved bonds and deduplication / fallback
        self.assertAlmostEqual(_extract_metric(doc, "bonds.per_pair.C-C.count"), 48.17)
        self.assertAlmostEqual(_extract_metric(doc, "bonds.per_pair.Pb-Br.count"), 192.68)
        self.assertAlmostEqual(_extract_metric(doc, "bonds.per_pair.Pb-Br#2.count"), 12.34)
        self.assertAlmostEqual(_extract_metric(doc, "bonds.per_pair.pair_3.count"), 5.17)

        # Pair-resolved materials_pairs with deduplication and fallbacks
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.Cs-Pb.pair_count"), 321.36)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.Cs-Pb#2.pair_count"), 514.04)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.1-2.pair_count"), 385.02)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.0-2.pair_count"), 768.85)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.Cs-unknown.pair_count"), 25.17)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.unknown-Br.pair_count"), 30.17)
        self.assertAlmostEqual(_extract_metric(doc, "materials_pairs.pair_6.pair_count"), 10.17)

        # Conserved energy special case
        self.assertIn("thermodynamics.conserved_energy.largest_change_per_particle", obs)
        self.assertNotIn("thermodynamics.conserved_energy.initial", obs)

        # Metadata, non-finite, bool, generic arrays, and ignored sections excluded
        for excluded in (
            "density_profile.axis",
            "density_profile.bins",
            "density_profile.species_count",
            "order_history.samples_recorded",
            "order_history.latest.time",
            "statistics.equilibration_discard",
            "statistics.msd_fit_skip",
            "materials_pairs.Cs-Pb.species_a_id",
            "materials_pairs.Cs-Pb.species_b_id",
            "materials_pairs.Cs-Pb.species_a",
            "materials_pairs.Cs-Pb.species_b",
            "materials_pairs.Cs-Pb.cutoff",
            "materials_pairs.Cs-Pb.axis",
            "materials_pairs.Cs-Pb.bins",
            "materials_pairs.Cs-Pb.axis_min",
            "materials_pairs.Cs-Pb.axis_length",
            "materials_pairs.Cs-Pb#2.overlap",
            "bonds.std_length",
            "thermodynamics.nan_value",
            "thermodynamics.inf_value",
            "thermodynamics.flag_bool",
            "ignored_section.value",
        ):
            self.assertNotIn(excluded, obs, f"{excluded} must stay excluded")
            with self.assertRaises(QueryValidationError):
                _extract_metric(doc, excluded, obs)


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class PairedMetricExtractionIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_every_advertised_observable_succeeds_and_missing_metric_error_is_safe(self) -> None:
        from research_mcp import _directory, paired_comparison_data, study_conditions_data

        bundle = _build_pair_sweep_bundle(self.root, "pair-sweep")
        with _directory(self.root) as root_fd:
            conds = study_conditions_data(root_fd, "pair-sweep", offset=0, limit=10)
            advertised = sorted(conds["conditions"][0]["observables"].keys())
            self.assertIn("bonds.per_pair.C-C.mean_length", advertised)
            self.assertIn("bonds.per_pair.Pb-Br#2.count", advertised)
            self.assertIn("materials_pairs.Cs-Pb#2.pair_count", advertised)

            for metric in advertised:
                report = paired_comparison_data(root_fd, "pair-sweep", 0, 1, metric)
                self.assertEqual(report["metric"], metric)
                self.assertEqual(report["summary"]["n"], 3)

            # Missing metric on a valid bundle surfaces a safe, distinct QueryValidationError
            with self.assertRaises(QueryValidationError) as ctx:
                paired_comparison_data(root_fd, "pair-sweep", 0, 1, "bonds.per_pair.DoesNotExist.count")
            msg = str(ctx.exception)
            self.assertIn("metric not found in run: bonds.per_pair.DoesNotExist.count", msg)
            self.assertNotIn(str(self.root), msg)
            self.assertNotIn("unavailable study", msg)

            # Corrupt run JSON still produces masked UnavailableStudyError without leaking paths
            (bundle / "run_c000_s17.json").write_text("{broken json", encoding="utf-8")
            with self.assertRaises(UnavailableStudyError) as bad_ctx:
                paired_comparison_data(root_fd, "pair-sweep", 0, 1, "bonds.per_pair.C-C.count")
            self.assertEqual(str(bad_ctx.exception), "unavailable study, invalid bundle or unknown seed")
            self.assertNotIn(str(self.root), str(bad_ctx.exception))

    @unittest.skipUnless(os.environ.get("HIVE_BIN"), "requires HIVE_BIN for native CLI parity")
    def test_native_bonded_sweep_advertised_observables_and_cli_parity(self) -> None:
        from research_mcp import _directory, paired_comparison_data, study_conditions_data

        hive_bin = os.environ["HIVE_BIN"]
        sweep_dir = self.root / "native_sweep"
        subprocess.run(
            [
                hive_bin,
                "sweep",
                "--preset",
                "21_graphene",
                "--backend",
                "cpu",
                "--steps",
                "20",
                "--seeds",
                "17,42",
                "--param",
                "simulation.targetVelocity=0.5,1.0",
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
            capture_output=True,
        )
        with _directory(self.root) as root_fd:
            conds = study_conditions_data(root_fd, "native_sweep", offset=0, limit=10)
            advertised = sorted(
                set(conds["conditions"][0]["observables"]).intersection(conds["conditions"][1]["observables"])
            )
            cc_metrics = [m for m in advertised if m.startswith("bonds.per_pair.C-C.")]
            self.assertGreaterEqual(len(cc_metrics), 4, f"expected C-C bond metrics, got {advertised}")

            for metric in advertised:
                res = paired_comparison_data(root_fd, "native_sweep", 0, 1, metric)
                self.assertEqual(res["metric"], metric)
                self.assertEqual(res["summary"]["n"], 2)

            # Verify Rust CLI --metric matches --all-metrics and Python MCP for C-C bond keys
            all_cli = json.loads(
                subprocess.check_output(
                    [
                        hive_bin,
                        "paired-sweep",
                        str(sweep_dir),
                        "--baseline",
                        "0",
                        "--candidate",
                        "1",
                        "--all-metrics",
                    ],
                    text=True,
                )
            )
            exp_cli = json.loads(
                subprocess.check_output(
                    [
                        hive_bin,
                        "paired-sweep",
                        str(sweep_dir),
                        "--baseline",
                        "0",
                        "--candidate",
                        "1",
                        *[arg for m in cc_metrics for arg in ("--metric", m)],
                    ],
                    text=True,
                )
            )
            all_by_metric = {c["metric"]: c for c in all_cli["comparisons"]}
            exp_by_metric = {c["metric"]: c for c in exp_cli["comparisons"]}
            for metric in cc_metrics:
                mcp = paired_comparison_data(root_fd, "native_sweep", 0, 1, metric)
                self.assertAlmostEqual(
                    mcp["summary"]["mean_delta"],
                    exp_by_metric[metric]["summary"]["mean_delta"],
                    places=12,
                )
                self.assertAlmostEqual(
                    all_by_metric[metric]["summary"]["mean_delta"],
                    exp_by_metric[metric]["summary"]["mean_delta"],
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
