"""Shared native hive-study/2 sweep fixture builders for sweep parity tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SEEDS = [17, 42]

ANALYTICS_PARAMS: dict[str, Any] = {
    "stats_discard": 0.2,
    "msd_fit_skip": 0.3,
    "rdf_r_max": 4.0,
    "rdf_bins": 32,
    "sq_q_points": 16,
    "density_axis": 2,
    "density_bins": 8,
    "velocity_bins": 16,
    "dbscan_radius": 1.5,
    "dbscan_min_points": 4,
    "dbscan_species_filter": None,
    "max_heavy_particles": 5000,
    "materials": None,
    "materials_pairs": [],
}
SERIES_STATS: dict[str, Any] = dict(
    zip(
        "n mean std sem inefficiency drift drift_err span min max".split(),
        [10, 0.5, 0.05, 0.015, 1.2, 0.001, 0.01, 0.2, 0.4, 0.6],
    )
)
DIFFUSION_FIT: dict[str, Any] = dict(
    d=0.125, slope=0.75, intercept=0.02, r2=0.99, alpha=1.01, t_from=0.02, t_to=0.08, n=8
)
RDF_SHELLS: dict[str, Any] = dict(first_peak_r=1.12, first_peak_g=2.45, first_min_r=1.58, coordination=11.4)

SAMPLE_MATERIALS_PAIR: dict[str, Any] = dict(
    species_a_id=0,
    species_b_id=1,
    axis_name="z",
    species_a=0,
    species_b=1,
    species_a_name="A",
    species_b_name="B",
    cutoff=1.5,
    axis=2,
    bins=8,
    count_a=16,
    count_b=16,
    pair_count=64,
    coordination_a=4.0,
    coordination_b=4.0,
    aggregate_count=1,
    largest_aggregate=16,
    overlap=0.72,
    axis_min=0.0,
    axis_length=10.0,
)

SAMPLE_MIXING: dict[str, Any] = dict(
    cutoff=1.5,
    contacts=120,
    unlike=58,
    unlike_fraction=0.4833,
    random_unlike=0.5161,
    mixing_ratio=0.9365,
    domains=4,
    largest_domain=11,
    species_counts=[16, 16],
    largest_by_species=[11, 9],
    pairs=[
        dict(a=0, b=0, contacts=30, fraction=0.25, random_fraction=0.2419, enrichment=1.033),
        dict(a=0, b=1, contacts=58, fraction=0.4833, random_fraction=0.5161, enrichment=0.9365),
        dict(a=1, b=1, contacts=32, fraction=0.2667, random_fraction=0.2419, enrichment=1.102),
    ],
)

SAMPLE_TRAJECTORY: dict[str, dict[str, float | None]] = {
    "contact_survival": {"mean_lifetime": 0.42, "survival_end": 0.15, "unfitted": None},
    "mixing": {"mean_unlike_fraction": 0.48, "mean_mixing_ratio": 0.94},
}

SAMPLE_SIM_OVERRIDES: dict[str, Any] = dict(
    dt=0.002,
    max_velocity=5.0,
    max_force=None,
    target_velocity=1.0,
    target_velocity_strength=None,
    passes_per_frame=4,
    boundary="periodic",
    integrator="velocityVerlet",
    thermostat="langevin",
    langevin_gamma=0.5,
    barostat="none",
    target_pressure=None,
    barostat_tau=None,
    compressibility=None,
    barostat_every=10,
    wall_sigma=None,
    wall_epsilon=None,
    cutoff_r=2.5,
    cutoff_d=None,
)


def _make_run_doc(
    *,
    seed: int,
    cond_idx: int,
    params: dict[str, float],
    include_curves: bool,
    trajectory_analyses: dict[str, Any] | None,
    preset_id: str | None = "lj-binary",
    sim_overrides: dict[str, Any] | None = None,
    materials_pairs: list[dict[str, Any]] | None = None,
    trajectory: dict[str, Any] | None = None,
    mixing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pval = -2.0 - cond_idx * 0.5 - seed * 0.01
    q6_val = 0.42 + cond_idx * 0.15 + seed * 0.001
    pk = {"q": 6.28, "s": 2.1 + cond_idx * 0.2}
    overrides: dict[str, Any] = {"params": {"simulation.count": 32, **params}}
    if sim_overrides is not None:
        overrides["sim"] = sim_overrides
    prov: dict[str, Any] = dict(
        schema_version="2.0.0",
        app_version="0.12.1",
        seed=seed,
        preset_id=preset_id,
        dt=0.002,
        backend="cpu",
        annealing=False,
        config_path="/secret/private/config.yml",
        overrides=overrides,
        analytics_params=ANALYTICS_PARAMS,
    )
    if trajectory_analyses is not None:
        prov["trajectory_analyses"] = trajectory_analyses

    doc: dict[str, Any] = dict(
        schema_version="2.0.0",
        backend="cpu",
        step=40,
        sim_time=0.08,
        particle_count=32,
        is_3d=True,
        box_size=[10.0, 10.0, 10.0],
        boundary="Periodic",
        integrator="VelocityVerlet",
        thermostat="Langevin",
        wall_seconds=0.15,
        extra_untrusted="must-not-leak",
        provenance=prov,
        caveats=dict(
            canonical_fluctuations=True,
            non_canonical_reason=None,
            drift_significant=dict(
                temperature=False, kinetic=False, potential=False, total=False, pressure=False
            ),
            omitted_reason=None,
            omitted_observables=[],
        ),
        thermodynamics=dict(
            kinetic_energy=1.0,
            potential_energy=pval,
            total_energy=1.0 + pval,
            temperature=0.9,
            msqv=1.8,
            pressure=0.4,
            samples_recorded=10,
        ),
        statistics=dict(
            equilibration_discard=0.2,
            msd_fit_skip=0.3,
            number_density=0.032,
            ensemble="Nvt",
            canonical_fluctuations=True,
            thermo=dict(
                temperature=SERIES_STATS,
                kinetic=SERIES_STATS,
                potential={**SERIES_STATS, "mean": pval},
                total=SERIES_STATS,
                pressure=SERIES_STATS,
                ensemble="Nvt",
                cv_per_particle=1.5,
            ),
            diffusion=DIFFUSION_FIT,
            per_species_diffusion={"A": DIFFUSION_FIT},
            rdf_shells=RDF_SHELLS,
            pair_rdf_shells={"A-A": RDF_SHELLS},
            structure_factor_peak=pk,
            pair_structure_factor_peaks={"A-A": pk},
        ),
        order_parameters=dict(
            psi4_local_mean=0.1,
            psi6_local_mean=0.2,
            q4_local_mean=0.15,
            q6_local_mean=q6_val,
            cutoff_used=1.5,
            qualified_fraction=0.95,
            mean_neighbors=10.5,
            psi4_global=0.05,
            psi6_global=0.12,
            q4_global=0.08,
            q6_global=q6_val * 0.8,
        ),
        order_history=dict(
            metric="q6",
            samples_recorded=5,
            latest={"time": 0.08, "value": q6_val * 0.8},
            stats={**SERIES_STATS, "mean": q6_val * 0.78},
        ),
        structure_factor=dict(q_points=4, peak=pk, pair_peaks={"A-A": pk}),
        clusters=dict(
            num_clusters=2,
            noise_count=3,
            mean_size=14.5,
            largest_cluster=18,
            size_histogram=[[11, 1], [18, 1]],
        ),
        density_profile=dict(axis=2, bins=8, segregation=0.04, species_count=1),
        materials=dict(
            species_a_id=0,
            species_b_id=0,
            axis_name="z",
            species_a=0,
            species_b=0,
            species_a_name="A",
            species_b_name="A",
            cutoff=1.5,
            axis=2,
            bins=8,
            count_a=32,
            count_b=32,
            pair_count=120,
            coordination_a=7.5,
            coordination_b=7.5,
            aggregate_count=2,
            largest_aggregate=18,
            overlap=0.85,
            axis_min=0.0,
            axis_length=10.0,
        ),
        bonds=dict(
            total_bonds=60,
            periodic_wrapping_bonds=4,
            mean_length=1.12,
            min_length=0.98,
            max_length=1.29,
            std_length=0.06,
            per_pair=[
                dict(
                    pair="A-A", count=60, mean_length=1.12, min_length=0.98, max_length=1.29, std_length=0.06
                )
            ],
        ),
        msd=dict(
            samples_recorded=8,
            latest=dict(
                time=0.08,
                msd=0.14,
                diffusion_coeff=0.125,
                per_species_msd=[0.14],
                per_species_diffusion=[0.125],
            ),
            diffusion=DIFFUSION_FIT,
            per_species_diffusion={"A": DIFFUSION_FIT},
        ),
        rdf=dict(r_max=4.0, bins=32, pair_count=1, shells=RDF_SHELLS, pair_shells={"A-A": RDF_SHELLS}),
        velocity_histogram=dict(
            mean_speed=1.2,
            rms_speed=1.34,
            bins=16,
            per_species={"A": dict(count=32, mass=1.0, mean_speed=1.2, rms_speed=1.34)},
        ),
    )
    if materials_pairs is not None:
        doc["materials_pairs"] = materials_pairs
    if trajectory is not None:
        doc["trajectory"] = trajectory
    if mixing is not None:
        doc["mixing"] = mixing
    if include_curves:
        doc["curves"] = {
            "order_history": [
                [0.00, 0.20 + cond_idx * 0.1],
                [0.02, 0.25 + cond_idx * 0.1],
                [0.04, 0.30 + cond_idx * 0.1],
                [0.06, 0.32 + cond_idx * 0.1],
                [0.08, q6_val * 0.8],
            ],
            "structure_factor": {
                "q": [1.5, 3.0, 6.28, 9.0],
                "s": [0.4, 0.9, 2.1 + cond_idx * 0.2, 1.05],
                "peak": [6.28, 2.1 + cond_idx * 0.2],
            },
        }
    return doc


def _build_native_sweep(
    root: Path,
    name: str,
    *,
    include_curves: bool = False,
    with_xyz: bool = True,
    traj_by_run: dict[tuple[int, int], dict[str, Any] | None] | None = None,
    doc_kwargs: dict[str, Any] | None = None,
) -> Path:
    folder = root / name
    folder.mkdir()
    conditions_summary = []
    conditions_manifest = []
    runs = []
    extra = doc_kwargs or {}
    for idx, vel in enumerate((0.5, 1.0)):
        params = {"simulation.targetVelocity": vel}
        run_files = []
        thermo_files = []
        xyz_files = []
        for seed in SEEDS:
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            xfile = f"run_c{idx:03}_s{seed}.xyz.gz"
            run_files.append(rfile)
            thermo_files.append(tfile)
            xyz_files.append(xfile)
            ta = traj_by_run.get((idx, seed)) if traj_by_run is not None else None
            doc = _make_run_doc(
                seed=seed,
                cond_idx=idx,
                params=params,
                include_curves=include_curves,
                trajectory_analyses=ta,
                **extra,
            )
            (folder / rfile).write_text(json.dumps(doc), encoding="utf-8")
            (folder / tfile).write_text("step,time,potential_energy\n0,0,-2.0\n", encoding="utf-8")
            if with_xyz:
                (folder / xfile).write_bytes(b"xyz-frame")
            runs.append(
                dict(
                    condition_index=idx,
                    seed=seed,
                    file=rfile,
                    thermo_file=tfile,
                    xyz_file=xfile if with_xyz else None,
                    wall_seconds=0.15,
                )
            )
        conditions_summary.append(
            dict(
                condition_index=idx,
                params=params,
                n_seeds=len(SEEDS),
                run_files=run_files,
                observables={
                    "statistics.thermo.potential.mean": {"mean": -2.0 - idx * 0.5, "std": 0.1, "sem": 0.07},
                    "order_parameters.q6_global": {"mean": 0.35 + idx * 0.12, "std": 0.02, "sem": 0.014},
                    "order_history.latest.value": {"mean": 0.35 + idx * 0.12, "std": 0.02, "sem": 0.014},
                },
            )
        )
        c_manifest: dict[str, Any] = dict(
            condition_index=idx, params=params, run_files=run_files, thermo_files=thermo_files
        )
        if with_xyz:
            c_manifest["xyz_files"] = xyz_files
        conditions_manifest.append(c_manifest)

    summary_doc = dict(
        name=name,
        backend="cpu",
        steps=40,
        seeds=SEEDS,
        fixed_overrides={"simulation.count": 32},
        axes=[{"path": "simulation.targetVelocity", "values": [0.5, 1.0]}],
        total_runs=len(runs),
        wall_seconds=0.6,
        analytics_params=ANALYTICS_PARAMS,
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,2\n1,2\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest_doc = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name=name,
        backend="cpu",
        seeds=SEEDS,
        steps=40,
        units="reduced",
        binary_version="0.12.1",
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
