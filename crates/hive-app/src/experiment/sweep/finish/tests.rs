use super::*;
use std::fmt::Write as _;

fn write_thermo_csv(dir: &Path, name: &str, volumes: Option<&[String]>) -> PathBuf {
    let path = dir.join(name);
    let hdr = "step,time,potential_energy,temperature,pressure,kinetic_energy";
    let mut csv = format!("{hdr}{}\n", if volumes.is_some() { ",volume" } else { "" });
    for i in 0..volumes.map_or(24, <[String]>::len) {
        let o = (i as f64 * 0.7).sin() * 0.05;
        let _ = write!(
            csv,
            "{},{:.4},{:.6},{:.6},{:.6},{:.6}",
            i * 4,
            i as f64 * 0.01,
            -1.5 + o,
            1.0 + o,
            0.5 + o,
            1.5 + o
        );
        if let Some(vols) = volumes {
            let _ = write!(csv, ",{}", vols[i]);
        }
        csv.push('\n');
    }
    std::fs::write(&path, csv).unwrap();
    path
}

#[test]
fn many_gpus_fit_into_the_record() {
    let names: Vec<String> = (0..9).map(|i| format!("{i}{}", "x".repeat(70))).collect();
    let named = |count: usize| name_gpus(&names[..count].iter().map(String::as_str).collect());
    assert_eq!(named(0), None);
    assert_eq!(named(2), Some(names[..2].join(", ")));
    let many = named(9).unwrap();
    assert!(many.ends_with(" and 6 more") && many.len() <= 256, "{many}");
}

#[test]
fn read_series_handles_optional_volume_and_unconverged_barostat() {
    let tmp = tempfile::tempdir().unwrap();
    let mut nvt_series = BTreeMap::new();
    read_series(
        &write_thermo_csv(tmp.path(), "nvt.csv", None),
        1,
        0.0,
        &mut nvt_series,
    )
    .unwrap();
    assert!(!nvt_series.contains_key("volume"));
    assert_eq!(nvt_series.len(), DIAGNOSED_COLUMNS.len());

    let vols = |base: f64| -> Vec<String> {
        (0..32)
            .map(|i| format!("{:.6}", base + (i as f64 * 0.5).sin()))
            .collect()
    };
    let mut npt = BTreeMap::new();
    read_series(
        &write_thermo_csv(tmp.path(), "npt1.csv", Some(&vols(100.0))),
        1,
        0.0,
        &mut npt,
    )
    .unwrap();
    read_series(
        &write_thermo_csv(tmp.path(), "npt2.csv", Some(&vols(150.0))),
        2,
        0.0,
        &mut npt,
    )
    .unwrap();
    drop_incomplete_optional_series(&mut npt, 2);
    assert_eq!(npt["volume"].len(), 2);
    let doc = build_native_diagnostics(
        StudyKind::Sweep,
        DIAGNOSED_COLUMN,
        &[ConditionDiagnosticInput {
            condition_index: 0,
            params: BTreeMap::new(),
            series: npt[DIAGNOSED_COLUMN].clone(),
            observables: npt,
        }],
    );
    let unconverged = unconverged_observables(&doc.conditions[0], false);
    assert!(
        unconverged.contains(&"volume".to_string()),
        "{unconverged:?}"
    );
}

#[test]
fn optional_volume_dropped_when_empty_or_partial_seeds() {
    let tmp = tempfile::tempdir().unwrap();
    let mut bad_vols = vec!["100.0".to_string(); 24];
    bad_vols[10].clear();
    let mut bad_series = BTreeMap::new();
    read_series(
        &write_thermo_csv(tmp.path(), "bad.csv", Some(&bad_vols)),
        1,
        0.0,
        &mut bad_series,
    )
    .unwrap();
    assert!(!bad_series.contains_key("volume"));

    let good_vols = vec!["100.0".to_string(); 24];
    let mut mixed = BTreeMap::new();
    read_series(
        &write_thermo_csv(tmp.path(), "good.csv", Some(&good_vols)),
        1,
        0.0,
        &mut mixed,
    )
    .unwrap();
    read_series(
        &write_thermo_csv(tmp.path(), "miss.csv", None),
        2,
        0.0,
        &mut mixed,
    )
    .unwrap();
    drop_incomplete_optional_series(&mut mixed, 2);
    assert!(!mixed.contains_key("volume"));
}
