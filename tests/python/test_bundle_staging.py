"""Tests for atomic sibling-directory staging and rollback of study bundle mutations."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import _paths
import bundle_staging
import qm_envelope
import research
import research_report
from test_qm_envelope import _make_sealed_research_bundle


def _snapshot_tree(directory: Path) -> dict[str, bytes]:
    """Capture relative paths and exact byte contents of every file in a bundle."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _mutate_temp_dirs(parent: Path) -> list[Path]:
    return [p for p in parent.iterdir() if p.name.startswith(".hive-mutate-")]


def _backup_temp_dirs(parent: Path) -> list[Path]:
    return [p for p in parent.iterdir() if p.name.startswith(".hive-backup-")]


def _dummy_qm_envelope(tool: str = "molecular_qm") -> dict[str, object]:
    return {
        "schema": qm_envelope.QM_SCHEMA,
        "tool": tool,
        "script": f"{tool}.py",
        "script_sha256": "0" * 64,
        "input": {"file": "water.xyz", "sha256": "1" * 64},
        "solver": {"method": "pbe", "basis": "sto-3g"},
        "summary": {"total_energy_eh": -74.9},
        "payload": {"total_energy_eh": -74.9},
    }


def _fake_sampling_module() -> SimpleNamespace:
    def _run(path: Path, mean_val: float) -> dict[str, object]:
        return {
            "file": Path(path).name,
            "n": 3,
            "first_step": 0,
            "last_step": 20,
            "step_stride": 10,
            "time_stride": 0.1,
            "nskip": 1,
            "t0_index": 0,
            "t0_step": 0,
            "retained": 3,
            "mean": mean_val,
            "fast_g": False,
            "g": 1.0,
            "n_eff": 3.0,
            "sem": 0.01,
            "naive_sem": 0.01,
            "warnings": [],
        }

    def _rep(count: int) -> dict[str, object]:
        return {
            "count": count,
            "common_start_step": 0,
            "common_n": 3,
            "rhat_bulk": 1.001,
            "rhat_folded": 1.001,
            "rhat": 1.001,
            "warnings": [],
        }

    def _diagnose_bundle(
        thermo_paths: list[Path],
        order_paths: list[Path],
        *,
        thermo_columns: tuple[str, ...] = ("potential_energy",),
        start_step: int = 0,
        stop_step: int | None = None,
        detect: bool = True,
    ) -> dict[str, object]:
        del start_step, stop_step
        observables = {
            col: {
                "column": col,
                "source": "thermo",
                "detect": detect,
                "runs": [_run(p, -1.05) for p in thermo_paths],
                "replicas": _rep(len(thermo_paths)),
            }
            for col in thermo_columns
        }
        primary = observables["potential_energy"]
        return {
            "column": "potential_energy",
            "detect": detect,
            "pymbar_version": "4.0.3",
            "runs": primary["runs"],
            "replicas": primary["replicas"],
            "observables": observables,
        }

    return SimpleNamespace(
        THERMO_COLUMNS=("potential_energy",),
        ORDER_COLUMNS_2D=("mean_abs_psi6", "global_psi6"),
        ORDER_COLUMNS_3D=("mean_q6", "global_q6"),
        diagnose_bundle=_diagnose_bundle,
    )


class StagedBundleMutationHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_copies_without_hardlinks_and_commits_cleanly(self) -> None:
        bundle = self.root / "study"
        (bundle / "run_c000_s17").mkdir(parents=True)
        (bundle / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
        (bundle / "run_c000_s17" / "thermo.csv").write_text("step,e\n0,-1\n", encoding="utf-8")

        with bundle_staging.staged_bundle_mutation(bundle) as stage:
            self.assertNotEqual(stage.resolve(), bundle.resolve())
            self.assertEqual(os.lstat(stage / "manifest.json").st_nlink, 1)
            self.assertEqual(os.lstat(stage / "run_c000_s17" / "thermo.csv").st_nlink, 1)
            (stage / "extra.txt").write_text("committed\n", encoding="utf-8")

        self.assertEqual((bundle / "extra.txt").read_text(encoding="utf-8"), "committed\n")
        self.assertEqual(os.lstat(bundle / "manifest.json").st_nlink, 1)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        self.assertEqual(_backup_temp_dirs(self.root), [])

    def test_exception_inside_stage_leaves_original_untouched(self) -> None:
        bundle = self.root / "study"
        bundle.mkdir()
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")
        before = _snapshot_tree(bundle)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            with bundle_staging.staged_bundle_mutation(bundle) as stage:
                (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")
                (stage / "orphan.json").write_text("{}\n", encoding="utf-8")
                raise RuntimeError("boom")

        self.assertEqual(_snapshot_tree(bundle), before)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        self.assertEqual(_backup_temp_dirs(self.root), [])

    def test_restores_backup_when_second_rename_fails(self) -> None:
        bundle = self.root / "study"
        bundle.mkdir()
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")
        before = _snapshot_tree(bundle)

        real_rename = Path.rename
        calls = 0

        def flaky_rename(self_path: Path, target: Path) -> Path:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated rename failure")
            return real_rename(self_path, target)

        with patch.object(Path, "rename", autospec=True, side_effect=flaky_rename):
            with self.assertRaisesRegex(OSError, "simulated rename failure"):
                with bundle_staging.staged_bundle_mutation(bundle) as stage:
                    (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")

        self.assertEqual(calls, 3)
        self.assertEqual(_snapshot_tree(bundle), before)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        self.assertEqual(_backup_temp_dirs(self.root), [])

    def test_preserves_backup_and_reports_path_when_swap_and_rollback_fail(self) -> None:
        bundle = self.root / "study"
        (bundle / "run_c000_s17").mkdir(parents=True)
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")
        (bundle / "run_c000_s17" / "thermo.csv").write_text("step,e\n0,-1\n", encoding="utf-8")
        before = _snapshot_tree(bundle)

        real_rename = Path.rename
        calls = 0

        def double_fail_rename(self_path: Path, target: Path) -> Path:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated swap failure")
            if calls == 3:
                raise OSError("simulated rollback failure")
            return real_rename(self_path, target)

        with patch.object(Path, "rename", autospec=True, side_effect=double_fail_rename):
            with self.assertRaises(OSError) as ctx:
                with bundle_staging.staged_bundle_mutation(bundle) as stage:
                    (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")

        self.assertEqual(calls, 3)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        backup_dirs = _backup_temp_dirs(self.root)
        self.assertEqual(len(backup_dirs), 1)
        preserved = backup_dirs[0] / bundle.name
        self.assertTrue(preserved.is_dir())
        self.assertIn(str(preserved), str(ctx.exception))
        self.assertIn("simulated swap failure", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)
        self.assertIn("simulated rollback failure", str(ctx.exception.__cause__))
        self.assertEqual(_snapshot_tree(preserved), before)

    def test_preserves_backup_when_concurrent_dir_blocks_resolved(self) -> None:
        bundle = self.root / "study"
        bundle.mkdir()
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")
        before = _snapshot_tree(bundle)

        real_rename = Path.rename
        calls = 0

        def rename_with_concurrent_blocker(self_path: Path, target: Path) -> Path:
            nonlocal calls
            calls += 1
            if calls == 2:
                bundle.mkdir()
                (bundle / "blocker.txt").write_text("concurrent\n", encoding="utf-8")
            return real_rename(self_path, target)

        with patch.object(Path, "rename", autospec=True, side_effect=rename_with_concurrent_blocker):
            with self.assertRaises(OSError) as ctx:
                with bundle_staging.staged_bundle_mutation(bundle) as stage:
                    (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")

        self.assertEqual(calls, 3)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        backup_dirs = _backup_temp_dirs(self.root)
        self.assertEqual(len(backup_dirs), 1)
        preserved = backup_dirs[0] / bundle.name
        self.assertIn(str(preserved), str(ctx.exception))
        self.assertEqual(_snapshot_tree(preserved), before)
        self.assertEqual((bundle / "blocker.txt").read_text(encoding="utf-8"), "concurrent\n")

    def test_cleans_up_empty_backup_dir_when_first_rename_fails(self) -> None:
        bundle = self.root / "study"
        bundle.mkdir()
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")
        before = _snapshot_tree(bundle)

        def fail_first_rename(self_path: Path, target: Path) -> Path:
            raise OSError("first rename failed")

        with patch.object(Path, "rename", autospec=True, side_effect=fail_first_rename):
            with self.assertRaisesRegex(OSError, "first rename failed"):
                with bundle_staging.staged_bundle_mutation(bundle) as stage:
                    (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")

        self.assertEqual(_snapshot_tree(bundle), before)
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        self.assertEqual(_backup_temp_dirs(self.root), [])

    def test_post_commit_backup_cleanup_failure_keeps_committed_bundle(self) -> None:
        bundle = self.root / "study"
        bundle.mkdir()
        (bundle / "manifest.json").write_text('{"v": 1}\n', encoding="utf-8")

        real_rmtree = shutil.rmtree

        def fail_backup_rmtree(path: os.PathLike[str] | str, *args: Any, **kwargs: Any) -> None:
            if Path(path).name.startswith(".hive-backup-"):
                raise OSError("backup cleanup failed")
            real_rmtree(path, *args, **kwargs)

        with patch.object(bundle_staging.shutil, "rmtree", side_effect=fail_backup_rmtree):
            with self.assertRaisesRegex(OSError, "backup cleanup failed"):
                with bundle_staging.staged_bundle_mutation(bundle) as stage:
                    (stage / "manifest.json").write_text('{"v": 2}\n', encoding="utf-8")

        self.assertEqual((bundle / "manifest.json").read_text(encoding="utf-8"), '{"v": 2}\n')
        self.assertEqual(_mutate_temp_dirs(self.root), [])
        self.assertEqual(len(_backup_temp_dirs(self.root)), 1)

    def test_rejects_symlink_directory(self) -> None:
        real_dir = self.root / "real"
        real_dir.mkdir()
        link = self.root / "link"
        link.symlink_to(real_dir)
        with self.assertRaisesRegex(ValueError, "regular study directory"):
            with bundle_staging.staged_bundle_mutation(link):
                pass


class BundleMutationRollbackTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_diagnose_bundle_rolls_back_on_seal_and_verify_failures(self) -> None:
        bundle = _make_sealed_research_bundle(self.root, "diag-rollback")
        before = _snapshot_tree(bundle)
        fake_sampling = _fake_sampling_module()

        with patch.dict(sys.modules, {"sampling": fake_sampling}):
            with patch.object(research, "_seal", side_effect=OSError("seal failed")):
                with self.assertRaisesRegex(OSError, "seal failed"):
                    research.diagnose_bundle(bundle)
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

        real_verify = research.verify
        verify_calls = 0

        def fail_second_verify(path: Path) -> int:
            nonlocal verify_calls
            verify_calls += 1
            if verify_calls == 2:
                raise ValueError("staged verify failed")
            return real_verify(path)

        with patch.dict(sys.modules, {"sampling": fake_sampling}):
            with patch.object(research, "verify", side_effect=fail_second_verify):
                with self.assertRaisesRegex(ValueError, "staged verify failed"):
                    research.diagnose_bundle(bundle)
        self.assertEqual(verify_calls, 2)
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

        # Confirm normal diagnose_bundle still commits cleanly and passes verify().
        with patch.dict(sys.modules, {"sampling": fake_sampling}):
            report = research.diagnose_bundle(bundle)
        self.assertEqual(report["column"], "potential_energy")
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

    def test_attach_qm_result_rolls_back_on_write_report_seal_and_verify_failures(self) -> None:
        bundle = _make_sealed_research_bundle(self.root, "qm-rollback")
        before = _snapshot_tree(bundle)
        env = _dummy_qm_envelope()

        with patch.object(research_report, "write_report", side_effect=FileNotFoundError("missing template")):
            with self.assertRaisesRegex(FileNotFoundError, "missing template"):
                research.attach_qm_result(bundle, env, seed=17, label="water")
        self.assertEqual(_snapshot_tree(bundle), before)
        self.assertFalse((bundle / "seed-17-qm-molecular_qm-water.json").exists())
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

        with patch.object(research, "_seal", side_effect=OSError("seal failed")):
            with self.assertRaisesRegex(OSError, "seal failed"):
                research.attach_qm_result(bundle, env, seed=17, label="water")
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

        real_verify = research.verify
        verify_calls = 0

        def fail_second_verify(path: Path) -> int:
            nonlocal verify_calls
            verify_calls += 1
            if verify_calls == 2:
                raise ValueError("staged verify failed")
            return real_verify(path)

        with patch.object(research, "verify", side_effect=fail_second_verify):
            with self.assertRaisesRegex(ValueError, "staged verify failed"):
                research.attach_qm_result(bundle, env, seed=17, label="water")
        self.assertEqual(verify_calls, 2)
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

        # Confirm successful attachment returns directory / filename and passes verify().
        attached = research.attach_qm_result(bundle, env, seed=17, label="water")
        self.assertEqual(attached, bundle / "seed-17-qm-molecular_qm-water.json")
        self.assertTrue(attached.is_file())
        research.verify(bundle)
        self.assertEqual(_mutate_temp_dirs(self.root), [])

    def test_preflight_and_cli_reject_artifact_key_collision_before_compute(self) -> None:
        bundle = _make_sealed_research_bundle(self.root, "qm-collision")
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        manifest["artifacts"]["seed-17-qm-molecular_qm-water"] = "config.yml"
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        research._seal(bundle, name="Study qm-collision", overwrite=True)
        research.verify(bundle)
        before = _snapshot_tree(bundle)

        with self.assertRaisesRegex(ValueError, "artifact key already exists"):
            research.preflight_qm_attachment(bundle, "molecular_qm", seed=17, label="water")

        with self.assertRaisesRegex(ValueError, "artifact key already exists"):
            research.attach_qm_result(bundle, _dummy_qm_envelope(), seed=17, label="water")
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)

        called = False

        def compute(_args: argparse.Namespace) -> dict[str, object]:
            nonlocal called
            called = True
            return {"total_energy_eh": -74.9}

        parser = argparse.ArgumentParser(prog="molecular_qm")
        qm_envelope.add_output_arguments(parser)
        args = parser.parse_args(["--study-dir", str(bundle), "--seed", "17", "--label", "water"])
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            qm_envelope.run_qm_cli(
                parser,
                compute,
                tool="molecular_qm",
                script_path=_paths.TOOLS_DIR / "molecular_qm.py",
                args=args,
            )
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("artifact key already exists", stderr.getvalue())
        self.assertFalse(called)
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)

    def test_preflight_rejects_invalid_artifacts_mapping_on_legacy_v1_bundle(self) -> None:
        bundle = _make_sealed_research_bundle(self.root, "qm-v1-bad-artifacts", schema="hive-research/1")
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        manifest["artifacts"] = ["not-a-dict"]
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        research._seal(bundle, name="Study qm-v1-bad-artifacts", overwrite=True)
        research.verify(bundle)
        before = _snapshot_tree(bundle)

        with self.assertRaisesRegex(ValueError, "invalid artifact mapping"):
            research.preflight_qm_attachment(bundle, "molecular_qm", seed=17, label="water")
        with self.assertRaisesRegex(ValueError, "invalid artifact mapping"):
            research.attach_qm_result(bundle, _dummy_qm_envelope(), seed=17, label="water")
        self.assertEqual(_snapshot_tree(bundle), before)
        research.verify(bundle)


if __name__ == "__main__":
    unittest.main()
