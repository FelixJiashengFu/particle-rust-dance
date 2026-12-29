"""Shared multi-axis sweep, curve-rich research, and lab fixtures for query filter tests."""

from __future__ import annotations

import json
from pathlib import Path

from fixtures import make_rich_lab_bundle, make_rich_sweep_bundle, make_rich_v1_bundle
from fixtures_sweep import RO_CRATE_DOC, SERIES_STATS


def make_multi_axis_sweep(root: Path, name: str) -> Path:
    folder = make_rich_sweep_bundle(root, name)
    summary = json.loads((folder / "sweep_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    base_cond = summary["conditions"][0]
    base_mcond = manifest["conditions"][0]
    seeds = manifest["seeds"]
    base_runs = {s: json.loads((folder / f"run_c000_s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    specs = [
        (0, {"temperature": 1.0, "density": 0.4}, True, False, -2.0, 0.30),
        (1, {"temperature": 1.0, "density": 0.8}, True, True, -3.5, 0.85),
        (2, {"temperature": 2.0, "density": 0.4}, False, False, -1.2, 0.15),
        (3, {"temperature": 1.0, "density": 0.6}, True, False, -2.8, 0.60),
    ]
    summary_conds = []
    manifest_conds = []
    for idx, params, canonical, drift, pot, q6 in specs:
        cav = {**base_cond["caveats"], "canonical_fluctuations": canonical, "any_drift_significant": drift}
        obs = {
            "statistics.thermo.potential.mean": {
                "mean": pot,
                "std": 0.1,
                "sem": 0.05,
                "min": pot - 0.1,
                "max": pot + 0.1,
                "n": len(seeds),
            },
            "order_parameters.q6_global": {
                "mean": q6,
                "std": 0.02,
                "sem": 0.01,
                "min": q6 - 0.02,
                "max": q6 + 0.02,
                "n": len(seeds),
            },
        }
        summary_conds.append(
            dict(condition_index=idx, params=params, n_seeds=len(seeds), caveats=cav, observables=obs)
        )
        run_files = [f"run_c{idx:03}_s{s}.json" for s in seeds]
        for s, rname in zip(seeds, run_files, strict=True):
            if not (folder / rname).exists():
                (folder / rname).write_text(json.dumps(base_runs[s]), encoding="utf-8")
        manifest_conds.append(dict(base_mcond, condition_index=idx, params=params, run_files=run_files))
    summary["conditions"] = summary_conds
    manifest["conditions"] = manifest_conds
    manifest["parameter_axes"] = [
        {"path": "temperature", "values": [1.0, 2.0]},
        {"path": "density", "values": [0.4, 0.6, 0.8]},
    ]
    (folder / "sweep_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run_doc = json.loads((folder / "run_c000_s17.json").read_text(encoding="utf-8"))
    run_doc["order_history"] = {
        "metric": "q6",
        "samples_recorded": 5,
        "latest": {"time": 0.5, "value": 0.55},
        "stats": SERIES_STATS,
    }
    run_doc["structure_factor"] = {"q_points": 5, "peak": {"q": 6.0, "s": 2.4}, "pair_peaks": {}}
    run_doc["curves"] = {
        "order_history": [[0.1, 0.15], [0.2, 0.25], [0.3, 0.35], [0.4, 0.45], [0.5, 0.55]],
        "structure_factor": {"q": [2.0, 4.0, 6.0, 8.0, 10.0], "s": [0.5, 1.2, 2.4, 1.1, 0.9]},
    }
    (folder / "run_c000_s17.json").write_text(json.dumps(run_doc), encoding="utf-8")
    return folder


def make_rich_research_with_curves(root: Path, name: str) -> Path:
    folder = make_rich_v1_bundle(root, name)
    thermo_lines = [
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure",
        *[f"{i * 4},{i * 0.04:.2f},1.0,-2.5,-1.5,{1.0 + i * 0.01:.2f},2.0,0.4" for i in range(26)],
    ]
    (folder / "seed-17.csv").write_text("\n".join(thermo_lines) + "\n", encoding="utf-8")
    order_lines = [
        "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6",
        *[
            f"{i * 20},{i * 0.2:.2f},3,32,1.5,4,30,0.9375,10.0,0.1,0.05,{0.3 + i * 0.05:.2f},0.2"
            for i in range(6)
        ],
    ]
    (folder / "seed-17-order.csv").write_text("\n".join(order_lines) + "\n", encoding="utf-8")
    sk_lines = [
        "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k",
        "0.5,1.5,1.0,6,5,32,3,0.4",
        "2.0,3.0,2.5,12,5,32,3,1.8",
        "4.5,5.5,5.0,18,5,32,3,2.6",
    ]
    (folder / "seed-17-sk.csv").write_text("\n".join(sk_lines) + "\n", encoding="utf-8")
    return folder


def make_three_state_lab(root: Path, name: str) -> Path:
    folder = make_rich_lab_bundle(root, name)
    study_doc = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    base_c0, base_c1 = study_doc["conditions"][0], study_doc["conditions"][1]
    base_c0["equilibration"]["status"] = "equilibrated"
    base_c0["metrics"] = {
        "angle_rms_deg": {"collapse_reason": None},
        "potential_per_site": {"collapse_reason": None},
    }
    base_c1["equilibration"]["status"] = "inconclusive"
    base_c1["metrics"] = {
        "angle_rms_deg": {"collapse_reason": "insufficient_valid_seeds"},
        "potential_per_site": {"collapse_reason": None},
    }
    c2 = json.loads(json.dumps(base_c1))
    c2["value"] = 120.0
    c2["equilibration"]["status"] = "not_equilibrated"
    # Mark seed 17 drifting in potential_per_site as well to test unique-seed counting.
    c2["equilibration"]["potential_per_site"]["seeds"][0]["drift_significant"] = True
    c2["metrics"] = {
        "angle_rms_deg": {"collapse_reason": None},
        "potential_per_site": {"collapse_reason": None},
    }
    study_doc["conditions"] = [base_c0, base_c1, c2]
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_status,equilibration_warnings\n"
        "0,4,angle_rms_deg,3,6.0,0.2,,,0,3,3,6,6,,,,,true,equilibrated,\n"
        "0,4,potential_per_site,3,-1.1,0.05,,,0,3,3,6,6,,,,,true,equilibrated,\n"
        "1,65,angle_rms_deg,3,,0.1,,,0,1,3,2,6,,,,,false,inconclusive,low_effective_samples\n"
        "1,65,potential_per_site,3,-1.6,0.05,-0.5,0.05,0,3,3,6,6,-0.6,-0.4,0.25,0.25,false,inconclusive,low_effective_samples\n"
        "2,120,angle_rms_deg,3,-2.5,0.1,-8.5,0.1,0,3,3,6,6,-9.0,-8.0,0.25,0.25,false,not_equilibrated,significant_drift\n"
        "2,120,potential_per_site,3,-2.1,0.05,-1.0,0.05,0,3,3,6,6,-1.1,-0.9,0.25,0.25,false,not_equilibrated,significant_drift\n",
        encoding="utf-8",
    )
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
        "0,17,10,1,0,0,1.0,0.0,0.0,1.1\n"
        "0,17,20,0,2,0,0.0,2.0,0.0,2.2\n"
        "0,17,20,3,4,0,3.0,4.0,0.0,3.3\n"
        "0,17,30,0,0,6,0.0,0.0,6.0,4.4\n"
        "1,17,20,1,0,0,1.0,0.0,0.0,5.5\n",
        encoding="utf-8",
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["conditions"] = [
        {"condition_index": 0, "params": {"strain": 4.0}},
        {"condition_index": 1, "params": {"strain": 65.0}},
        {"condition_index": 2, "params": {"strain": 120.0}},
    ]
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")
    return folder


def make_drift_free_lab(root: Path, name: str) -> Path:
    folder = make_rich_lab_bundle(root, name)
    study_doc = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    for cond in study_doc["conditions"]:
        eq = cond["equilibration"]
        eq["status"] = "equilibrated"
        eq["equilibrated"] = True
        eq["warnings"] = []
        for obs_key in ("temperature", "potential_per_site"):
            eq[obs_key]["any_drift_significant"] = False
            for seed_entry in eq[obs_key]["seeds"]:
                seed_entry["drift_significant"] = False
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    return folder
