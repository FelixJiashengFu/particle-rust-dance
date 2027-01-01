use std::fs;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;

use super::*;

fn write_pair_metric_sweep(dir: &Path) {
    let seeds = [17u64, 42, 73];
    let mut conditions = Vec::new();
    let mut runs = Vec::new();
    for idx in 0usize..2 {
        conditions.push(json!({
            "condition_index": idx,
            "params": { "b": idx }
        }));
        for (s_pos, seed) in seeds.into_iter().enumerate() {
            let offset = (idx as f64) * 1.5 + (s_pos as f64) * 0.25;
            let filename = format!("run_c{idx:03}_s{seed}.json");
            runs.push(json!({
                "condition_index": idx,
                "seed": seed,
                "file": filename
            }));
            let run_data = json!({
                "step": 20,
                "provenance": {
                    "seed": seed,
                    "overrides": { "params": { "a": 1, "b": idx } }
                },
                "thermodynamics": {
                    "temperature": 1.0 + offset,
                    "conserved_energy": {
                        "initial": 100.0,
                        "largest_change_per_particle": 0.001 + offset * 0.01
                    }
                },
                "density_profile": {
                    "axis": 0,
                    "bins": 16,
                    "segregation": 0.2 + offset * 0.05
                },
                "statistics": {
                    "equilibration_discard": 0.2,
                    "number_density": 0.8 + offset * 0.01
                },
                "bonds": {
                    "total_bonds": 100.0 + offset * 10.0,
                    "std_length": null,
                    "per_pair": [
                        {
                            "pair": "Pb-Br",
                            "count": 80.0 + offset * 4.0,
                            "mean_length": 1.60 + offset * 0.02
                        },
                        {
                            "pair": "Pb-Br",
                            "count": 12.0 + offset * 2.0,
                            "mean_length": 1.85 + offset * 0.03
                        },
                        {
                            "pair": "  ",
                            "count": 5.0 + offset,
                            "mean_length": 2.10 + offset * 0.01
                        }
                    ]
                },
                "materials_pairs": [
                    {
                        "species_a_id": 0,
                        "species_b_id": 1,
                        "species_a_name": "Cs",
                        "species_b_name": "Pb",
                        "cutoff": 3.0,
                        "axis": 0,
                        "pair_count": 320.0 + offset * 8.0,
                        "coordination_a": 5.0 + offset * 0.1
                    },
                    {
                        "species_a_id": 0,
                        "species_b_id": 1,
                        "species_a_name": "Cs",
                        "species_b_name": "Pb",
                        "cutoff": 4.0,
                        "pair_count": 512.0 + offset * 12.0,
                        "overlap": null
                    },
                    {
                        "species_a_id": 1,
                        "species_b_id": 2,
                        "species_a_name": "",
                        "species_b_name": "  ",
                        "pair_count": 384.0 + offset * 6.0
                    },
                    {
                        "species_a": 0,
                        "species_b": 2,
                        "pair_count": 768.0 + offset * 5.0
                    },
                    {
                        "pair_count": 10.0 + offset
                    }
                ]
            });
            fs::write(dir.join(&filename), serde_json::to_vec(&run_data).unwrap()).unwrap();
        }
    }
    let manifest = json!({
        "steps": 20,
        "seeds": seeds,
        "fixed_overrides": { "a": 1 },
        "conditions": conditions,
        "runs": runs
    });
    fs::write(
        dir.join("sweep_summary.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
}

fn make_pair_args(folder: &Path, metrics: Vec<String>, all_metrics: bool) -> Args {
    Args {
        folder: folder.to_path_buf(),
        baseline: 0,
        candidate: vec![1],
        all_conditions: false,
        metric: metrics,
        all_metrics,
        out: None,
        out_csv: None,
        out_md: None,
        fail_on_caveats: false,
        p_adjust: PAdjustMethod::Holm,
    }
}

#[test]
fn explicit_metric_matches_all_metrics_for_pair_and_deduplicated_observables() {
    let dir = TempDir::new().unwrap();
    write_pair_metric_sweep(dir.path());

    let all_report =
        compare(&make_pair_args(dir.path(), vec![], true)).expect("--all-metrics should succeed");
    let target_metrics = vec![
        "bonds.per_pair.Pb-Br.count".to_string(),
        "bonds.per_pair.Pb-Br.mean_length".to_string(),
        "bonds.per_pair.Pb-Br#2.count".to_string(),
        "bonds.per_pair.Pb-Br#2.mean_length".to_string(),
        "bonds.per_pair.pair_2.count".to_string(),
        "materials_pairs.Cs-Pb.pair_count".to_string(),
        "materials_pairs.Cs-Pb#2.pair_count".to_string(),
        "materials_pairs.1-2.pair_count".to_string(),
        "materials_pairs.0-2.pair_count".to_string(),
        "materials_pairs.pair_4.pair_count".to_string(),
        "thermodynamics.conserved_energy.largest_change_per_particle".to_string(),
    ];

    let explicit_report = compare(&make_pair_args(dir.path(), target_metrics.clone(), false))
        .expect("explicit --metric should succeed on array-backed and #2 pair keys");
    assert_eq!(explicit_report.comparison_count, target_metrics.len());

    for metric in &target_metrics {
        let all_entry = all_report
            .comparisons
            .iter()
            .find(|c| &c.metric == metric)
            .unwrap_or_else(|| panic!("missing {metric} in --all-metrics report"));
        let exp_entry = explicit_report
            .comparisons
            .iter()
            .find(|c| &c.metric == metric)
            .unwrap_or_else(|| panic!("missing {metric} in explicit --metric report"));

        assert_eq!(exp_entry.pairs.len(), all_entry.pairs.len());
        for (ep, ap) in exp_entry.pairs.iter().zip(&all_entry.pairs) {
            assert_eq!(ep.seed, ap.seed);
            assert!((ep.baseline - ap.baseline).abs() < 1e-12);
            assert!((ep.candidate - ap.candidate).abs() < 1e-12);
            assert!((ep.delta - ap.delta).abs() < 1e-12);
        }
        assert!(
            (exp_entry.summary.stats.mean_delta - all_entry.summary.stats.mean_delta).abs() < 1e-12
        );
    }
}

#[test]
fn explicit_metric_rejects_excluded_metadata_and_missing_keys() {
    let dir = TempDir::new().unwrap();
    write_pair_metric_sweep(dir.path());

    for excluded in [
        "density_profile.axis",
        "density_profile.bins",
        "statistics.equilibration_discard",
        "materials_pairs.Cs-Pb.cutoff",
        "materials_pairs.Cs-Pb.axis",
        "thermodynamics.conserved_energy.initial",
        "bonds.std_length",
        "materials_pairs.Cs-Pb#2.overlap",
        "bonds.per_pair.NonExistent.count",
    ] {
        let err = compare(&make_pair_args(
            dir.path(),
            vec![excluded.to_string()],
            false,
        ))
        .expect_err(&format!("{excluded} must be rejected"));
        assert!(
            format!("{err:#}").contains("expected finite numeric"),
            "unexpected error for {excluded}: {err:#}"
        );
    }
}
