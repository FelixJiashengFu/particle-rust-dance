"""Cross-language contract tests: run all five native Rust CLI exporters and validate via hive-study/2 and Research MCP."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
from bundle_contract import validate_manifest_v2
from research import verify
from research_mcp import (
    _directory,
    _thermo_curve,
    deepmd_summary_data,
    energy_summary_data,
    fluid_summary_data,
    landscape_summary_data,
    list_studies_data,
    order_curve_data,
    order_summary_data,
    paired_comparison_data,
    qm_results_data,
    sampling_diagnostics_data,
    seed_summary_data,
    structure_factor_data,
    study_conditions_data,
    umbrella_summary_data,
    zao_conformer_summary_data,
)
from research_mcp_pkg.deepmd import _summarize_observables
from research_mcp_pkg.landscape import _project_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors")
class DeepmdObservablesTests(unittest.TestCase):
    def test_legacy_and_chair_columns_are_strictly_distinguished(self) -> None:
        header = "step,time_fs,potential_eV,kinetic_eV,total_eV,delta_total_meV,internal_K,mean_cc_A"
        row = "0,0,-1.4,0.2,-1.2,0,300,1.53"
        with TemporaryDirectory() as tmp, _directory(Path(tmp)) as fd:
            path = Path(tmp) / "observables.csv"
            path.write_text(f"{header}\n{row}\n", encoding="utf-8")
            old = _summarize_observables(fd, 1)
            self.assertNotIn("chair", old["stats"])
            self.assertEqual(old["stats"]["mean_cc_A"]["mean"], 1.53)
            for col, extra in ((",chair", ""), (",chair", ",NaN"), (",other", ",0.5"), ("", ",0.5")):
                path.write_text(f"{header}{col}\n{row}{extra}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    _summarize_observables(fd, 1)


def _resolve_hive_bin() -> Path | None:
    if env_bin := os.environ.get("HIVE_BIN"):
        candidate = Path(env_bin)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.is_file():
            return candidate
    for rel in ("target/debug/particle-hive-rs", "target/release/particle-hive-rs"):
        candidate = REPO_ROOT / rel
        if candidate.is_file():
            return candidate
    return None


class LandscapeMetadataTests(unittest.TestCase):
    def test_only_named_coordinate_fields_survive(self) -> None:
        axis = {"unit": "deg", "periodic": True, "label": "Dihedral 1-2-3-4"}
        meta = _project_metadata({"x": {**axis, "atoms": [1, 2, 3, 4]}, "y": axis, "ignored": "test"})
        self.assertEqual(meta["x"], axis)
        self.assertEqual(meta["y"], axis)
        self.assertNotIn("ignored", meta)
        self.assertEqual(_project_metadata({"x_unit": "rad"}), {"x_unit": "rad"})
        invalid_fields: list[dict[str, object]] = [
            {"unit": "unknown"},
            {"label": "x\ny"},
            {"periodic": 1},
            {"label": "角" * 54},
        ]
        for invalid in invalid_fields:
            with self.assertRaises(ValueError):
                _project_metadata({"x": {**axis, **invalid}})


_FLUID_STATE_CFG = """name: IdealFluidState
simulation:
  count: 27
  threeDimensions: true
  size: { width: 10.0, height: 10.0, depth: 10.0 }
  boundary: periodic
  initialLattice: true
  initTemperature: 1.0
  minGridSize: 2.5
  dT: 0.005
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  maxVelocity: 1000
  maxForce: 1000000
  compressibility: 1.0
  barostatTau: 1.0
  barostatEvery: 10
particles:
  A: { mass: 1, distribution: 1, radius: 0.5 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
"""

_FLUID_VISC_CFG = """name: SimpleFluidVisc
simulation:
  count: 27
  threeDimensions: true
  size: { width: 8.0, height: 8.0, depth: 8.0 }
  boundary: periodic
  initialLattice: true
  initTemperature: 1.0
  minGridSize: 2.5
  dT: 0.005
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  maxVelocity: 1000
  maxForce: 1000000
particles:
  A: { mass: 1, distribution: 1, radius: 0.5 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
"""


def _check_file(folder: Path):
    def _check(name: str, _limit: int) -> None:
        if not (folder / name).is_file():
            raise ValueError(f"missing {name}")

    return _check


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class NativeStudyBundlesMCPTests(unittest.TestCase):
    hive_bin: Path | None = None
    tmp_dir: TemporaryDirectory[str]
    root: Path
    work: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.hive_bin = _resolve_hive_bin()
        if cls.hive_bin is None:
            raise unittest.SkipTest("particle-hive-rs binary not built; set HIVE_BIN or run cargo build")
        cls.tmp_dir = TemporaryDirectory()
        base = Path(cls.tmp_dir.name)
        cls.root = base / "studies"
        cls.work = base / "work"
        cls.root.mkdir()
        cls.work.mkdir()

        cls._run_cli(
            "energy",
            "hydrogen",
            str(REPO_ROOT / "tools/examples/energy/hydrogen.csv"),
            "--out",
            str(cls.root / "energy-hydrogen"),
        )
        cls._run_cli(
            "energy",
            "transport",
            str(REPO_ROOT / "tools/examples/energy/transport.csv"),
            "--start",
            "1",
            "--stop",
            "4",
            "--out",
            str(cls.root / "energy-transport"),
        )
        cls._run_cli("deepmd", "--steps", "2", "--out", str(cls.root / "deepmd-chair"))

        umb_csv = cls.work / "umbrella.csv"
        lines = ["window,step,cv,center,kappa"]
        for i, counts in enumerate([[15, 7, 1], [5, 18, 5], [1, 11, 20]]):
            step = 0
            for j, count in enumerate(counts):
                for _ in range(count):
                    lines.append(f"w{i},{step},{j - 1},{i - 1},{1 + i}")
                    step += 1
        umb_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cls._run_cli(
            "umbrella",
            str(umb_csv),
            "--min",
            "-1.5",
            "--max",
            "1.5",
            "--bins",
            "3",
            "--unit",
            "nm",
            "--bootstrap",
            "50",
            "--block-size",
            "2",
            "--out",
            str(cls.root / "umbrella-wham"),
        )

        # Disconnected 2D landscape to exercise sampling warnings.
        land_csv = cls.work / "landscape.csv"
        land_rows = ["frame,time_ps,x,y,weight"]
        for i in range(40):
            x, y = (0.1, 0.1) if i < 20 else (0.9, 0.9)
            land_rows.append(f"{i},{i * 0.1:.1f},{x},{y},1.0")
        land_csv.write_text("\n".join(land_rows) + "\n", encoding="utf-8")
        cls._run_cli(
            "landscape",
            str(land_csv),
            "--bins-x",
            "6",
            "--bins-y",
            "6",
            "--x-range",
            "0.0",
            "1.0",
            "--y-range",
            "0.0",
            "1.0",
            "--region-a",
            "0,1,0,1",
            "--region-b",
            "4,5,4,5",
            "--out",
            str(cls.root / "landscape-2d"),
        )

        state_cfg = cls.work / "fluid_state.yml"
        state_cfg.write_text(_FLUID_STATE_CFG, encoding="utf-8")
        cls._run_cli(
            "fluid",
            "state",
            str(state_cfg),
            "--pressure",
            "0.5",
            "--seeds",
            "1,2",
            "--equilibrate",
            "5",
            "--steps",
            "319",
            "--sample-every",
            "4",
            "--backend",
            "cpu",
            "--out",
            str(cls.root / "fluid-state"),
        )

        visc_cfg = cls.work / "fluid_visc.yml"
        visc_cfg.write_text(_FLUID_VISC_CFG, encoding="utf-8")
        cls._run_cli(
            "fluid",
            "viscosity",
            str(visc_cfg),
            "--seeds",
            "1,2",
            "--equilibrate",
            "20",
            "--steps",
            "200",
            "--sample-every",
            "2",
            "--window",
            "0.2",
            "--backend",
            "cpu",
            "--out",
            str(cls.root / "fluid-viscosity"),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp_dir"):
            cls.tmp_dir.cleanup()

    @classmethod
    def _run_cli(cls, *args: str) -> subprocess.CompletedProcess[str]:
        assert cls.hive_bin is not None
        res = subprocess.run(
            [str(cls.hive_bin), *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"CLI failed ({args}): {res.stderr}\n{res.stdout}")
        return res

    def test_seed_summary_accepts_full_native_mixing_and_rdf_tables(self) -> None:
        config = self.work / "mixture.yml"
        config.write_text(
            "simulation: {count: 256, dT: 0.004, size: {width: 32, height: 32}, initialLattice: true, "
            "minGridSize: 2.5, integrator: langevin, langevinGamma: 1, boundary: periodic}\nparticles:\n"
            + "".join(f"  S{i}: {{mass: 1, radius: 0.4, distribution: 1}}\n" for i in range(65)),
            encoding="utf-8",
        )
        directory = self.work / "mixture"
        args = ["--param", "simulation.targetVelocity=1.0,1.2", "--seeds", "11,17", "--steps", "18"]
        self._run_cli("sweep", str(config), *args, "--thermo-every", "3", "--out-dir", str(directory))
        with _directory(self.work) as root_fd:
            result = seed_summary_data(root_fd, "mixture", 11, condition=0)
        self.assertEqual(result["mixing"]["pairs_total"], 65 * 66 // 2)
        self.assertEqual(len(result["mixing"]["pairs"]), 256)
        self.assertEqual(len(result["velocity_histogram"]["per_species"]), 65)
        self.assertGreater(len(result["statistics"]["pair_rdf_shells"]), 64)

    def test_all_native_bundles_validate_and_reject_tampering(self) -> None:
        expected_kinds = {
            "energy-hydrogen": ("energy", "physical", "results.json"),
            "energy-transport": ("energy", "reduced", "results.json"),
            "deepmd-chair": ("deepmd", "physical", "metadata.json"),
            "umbrella-wham": ("umbrella", "physical", "profile.json"),
            "landscape-2d": ("landscape", "reduced", "landscape.json"),
            "fluid-state": ("fluid", "reduced", "summary.json"),
            "fluid-viscosity": ("fluid", "reduced", "summary.json"),
        }
        for name, (kind, units, payload_file) in expected_kinds.items():
            bundle = self.root / name
            with self.subTest(bundle=name):
                self.assertTrue((bundle / "manifest.json").is_file())
                self.assertTrue((bundle / "ro-crate-metadata.json").is_file())
                self.assertTrue((bundle / "SHA256SUMS.txt").is_file())
                manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
                meta, _ = validate_manifest_v2(manifest, check_file=_check_file(bundle))
                self.assertEqual(meta["study_kind"], kind)
                self.assertEqual(meta["units"], units)
                self.assertGreaterEqual(verify(bundle), 5)

                # Tamper check on a copy: missing payload fails validate_manifest_v2 and verify.
                with TemporaryDirectory() as tmp:
                    copy_dir = Path(tmp) / name
                    shutil.copytree(bundle, copy_dir)
                    (copy_dir / payload_file).unlink()
                    with self.assertRaises(ValueError):
                        validate_manifest_v2(manifest, check_file=_check_file(copy_dir))
                    with self.assertRaises(ValueError):
                        verify(copy_dir)

    def test_list_studies_discovers_all_native_bundles_with_zero_skips(self) -> None:
        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=50)
            self.assertEqual(listed["skipped"], [])
            by_name = {entry["study"]: entry for entry in listed["studies"]}
            self.assertEqual(
                set(by_name),
                {
                    "energy-hydrogen",
                    "energy-transport",
                    "deepmd-chair",
                    "umbrella-wham",
                    "landscape-2d",
                    "fluid-state",
                    "fluid-viscosity",
                },
            )
            self.assertEqual(by_name["energy-hydrogen"]["study_kind"], "energy")
            self.assertEqual(by_name["deepmd-chair"]["study_kind"], "deepmd")
            self.assertEqual(by_name["umbrella-wham"]["study_kind"], "umbrella")
            self.assertEqual(by_name["landscape-2d"]["study_kind"], "landscape")
            self.assertEqual(by_name["fluid-state"]["study_kind"], "fluid")
            self.assertEqual(by_name["fluid-viscosity"]["study_kind"], "fluid")

    def test_typed_mcp_tools_expose_metrics_provenance_and_warnings(self) -> None:
        with _directory(self.root) as root_fd:
            # Energy
            eh = energy_summary_data(root_fd, "energy-hydrogen")
            self.assertEqual(eh["mode"], "hydrogen")
            self.assertTrue(eh["synthetic"])
            self.assertEqual(len(eh["source_sha256"]), 64)
            self.assertIn("runs", eh["summary"])

            et = energy_summary_data(root_fd, "energy-transport")
            self.assertEqual(et["mode"], "transport")
            self.assertTrue(et["warnings"])
            self.assertIn("fits", et["summary"])

            # DeePMD
            dm = deepmd_summary_data(root_fd, "deepmd-chair")
            self.assertEqual(dm["metadata"]["format"], "cyclohexane-se-a/1")
            self.assertIn("chair", dm["metadata"]["domain"].lower())
            self.assertEqual(len(dm["metadata"]["model_sha256"]), 64)
            self.assertEqual(dm["observables"]["frames"], 3)
            chair = dm["observables"]["stats"]["chair"]
            self.assertLessEqual(chair["min"], dm["observables"]["initial"]["chair"])
            self.assertLessEqual(dm["observables"]["final"]["chair"], chair["max"])
            self.assertGreater(chair["mean"], 0.0)

            # Umbrella
            um = umbrella_summary_data(root_fd, "umbrella-wham")
            self.assertEqual(um["schema"], "particle-umbrella/1")
            self.assertEqual(um["profile"]["unit"], "nm")
            self.assertEqual(um["profile"]["bootstrap"]["requested"], 50)
            self.assertIsInstance(um["warnings"], list)

            # Landscape
            ls = landscape_summary_data(root_fd, "landscape-2d")
            self.assertEqual(ls["schema"], "particle-landscape/1")
            for axis in ("x", "y"):
                self.assertEqual(
                    ls["metadata"][axis], {"label": axis.upper(), "unit": "1", "periodic": False}
                )
            self.assertIn("disconnected_support", ls["warnings"])
            self.assertGreater(ls["surface"]["kish_ess"], 0)
            self.assertIsNotNone(ls["regions"]["comparison"]["delta_f_kbt"])

            # Fluid state
            fs = fluid_summary_data(root_fd, "fluid-state")
            self.assertEqual(fs["mode"], "state")
            self.assertEqual(fs["schema"], "particle-fluid-state/1")
            self.assertTrue(any("R-hat" in w or "Fewer than four" in w for w in fs["warnings"]))
            self.assertIn("density", fs["summary"]["response"])

            # Fluid viscosity
            fv = fluid_summary_data(root_fd, "fluid-viscosity")
            self.assertEqual(fv["mode"], "viscosity")
            self.assertEqual(fv["schema"], "particle-fluid-viscosity/1")
            self.assertTrue(fv["warnings"])
            self.assertIn("viscosity", fv["summary"])

    def test_existing_study_scoped_mcp_tools_return_structured_dicts_without_error(self) -> None:
        studies = [
            ("energy-hydrogen", 0),
            ("deepmd-chair", 0),
            ("umbrella-wham", 42),
            ("landscape-2d", 0),
            ("fluid-state", 1),
            ("fluid-viscosity", 1),
        ]
        with _directory(self.root) as root_fd:
            for study, seed in studies:
                with self.subTest(study=study):
                    results = [
                        sampling_diagnostics_data(root_fd, study),
                        study_conditions_data(root_fd, study),
                        paired_comparison_data(root_fd, study, 0, 1, "temperature"),
                        _thermo_curve(root_fd, study, seed, 0, 10),
                        seed_summary_data(root_fd, study, seed),
                        qm_results_data(root_fd, study),
                        order_summary_data(root_fd, study),
                        order_curve_data(root_fd, study, seed),
                        structure_factor_data(root_fd, study, seed=seed),
                        zao_conformer_summary_data(root_fd, study),
                    ]
                    for res in results:
                        self.assertIsInstance(res, dict)
                        self.assertEqual(res["study"], study)
                    for unavailable_res in (
                        results[0],
                        results[2],
                        results[3],
                        results[4],
                        results[6],
                        results[7],
                        results[8],
                        results[9],
                    ):
                        self.assertEqual(unavailable_res["status"], "unavailable")

            # Cross-kind calls on new typed tools return status="unavailable".
            self.assertEqual(energy_summary_data(root_fd, "deepmd-chair")["status"], "unavailable")
            self.assertEqual(deepmd_summary_data(root_fd, "energy-hydrogen")["status"], "unavailable")
            self.assertEqual(umbrella_summary_data(root_fd, "landscape-2d")["status"], "unavailable")
            self.assertEqual(landscape_summary_data(root_fd, "umbrella-wham")["status"], "unavailable")
            self.assertEqual(fluid_summary_data(root_fd, "energy-hydrogen")["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
