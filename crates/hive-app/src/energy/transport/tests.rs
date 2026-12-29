use super::*;

fn series(msd: &[(f64, f64)]) -> Vec<Row> {
    msd.iter()
        .enumerate()
        .map(|(i, &(c, s))| {
            let t = (i + 1) as f64;
            Row::from([
                ("lag_frames".into(), (i + 1).to_string()),
                ("lag_time".into(), t.to_string()),
                ("origins".into(), (msd.len() + 12 - i).to_string()),
                ("dimensions".into(), "2".into()),
                ("cell_measure".into(), "2".into()),
                ("kbt".into(), "0.5".into()),
                ("charged_particles".into(), "2".into()),
                ("collective_msd".into(), c.to_string()),
                ("self_msd".into(), s.to_string()),
                ("distinct_msd".into(), (c - s).to_string()),
                (
                    "collective_over_self".into(),
                    if s > 0. {
                        (c / s).to_string()
                    } else {
                        String::new()
                    },
                ),
                ("sigma_collective_lag".into(), (c / (4. * t)).to_string()),
                ("sigma_self_lag".into(), (s / (4. * t)).to_string()),
            ])
        })
        .collect()
}

fn window(start: f64, stop: f64) -> Settings {
    Settings {
        start,
        stop,
        ..Default::default()
    }
}

#[test]
fn slope_fit_uses_intercept_and_excludes_points_beyond_window() {
    let rows = series(&[
        (9., 18.),
        (15., 30.),
        (21., 42.),
        (27., 54.),
        (33., 66.),
        (39., 78.),
    ]);
    let r = analyze(&rows, &window(2., 5.)).unwrap();
    let fit = &r["fits"][0];
    assert_eq!(fit["intercept"], 3.);
    assert_eq!(fit["slope"], 6.);
    assert_eq!(fit["sigma"], 1.5);
    assert_eq!(fit["sigma_trim_end"], 1.5);
    assert_eq!(fit["sensitivity_pct"], 0.);
    assert_eq!(fit["r_squared"], 1.);
    assert_eq!(r["haven_ratio"], 2.);
    assert!(fit["series"][0]["fitted_msd"].is_null());
    assert!(fit["series"][5]["fitted_msd"].is_null());
    assert_eq!(fit["series"][1]["fitted_msd"], 15.);
    assert_eq!(fit["series"][1]["sigma_lag"], 1.875);
}

#[test]
fn cancellation_and_negative_slopes_preserve_undefined_quantities() {
    let r = analyze(&series(&[(0., 0.); 5]), &window(0., 5.)).unwrap();
    assert_eq!(r["fits"][0]["sigma"], 0.);
    assert!(r["fits"][0]["r_squared"].is_null());
    assert!(r["fits"][0]["sensitivity_pct"].is_null());
    assert!(r["haven_ratio"].is_null());
    let rows = series(&[(5., 3.), (4., 4.), (3., 5.), (2., 6.)]);
    let r = analyze(&rows, &window(0., 5.)).unwrap();
    assert_eq!(r["fits"][0]["slope"], -1.);
    assert!(r["fits"][0]["sigma"].is_null());
    assert!(r["haven_ratio"].is_null());
}

#[test]
fn detects_sensitivity_and_validates_unselected_rows() {
    let rows = series(&[
        (1., 1.),
        (2., 2.),
        (3., 3.),
        (4., 4.),
        (5., 5.),
        (6., 6.),
        (7., 7.),
        (16., 8.),
    ]);
    let r = analyze(&rows, &window(1., 8.)).unwrap();
    assert_eq!(r["fits"][0]["sigma_trim_end"], 0.25);
    assert!(r["fits"][0]["sensitivity_pct"].as_f64().unwrap() > 20.);
    for (key, value) in [
        ("lag_time", "8.5"),
        ("origins", "3"),
        ("dimensions", "3"),
        ("collective_over_self", ""),
        ("kbt", "NaN"),
        ("sigma_collective_lag", "0.1"),
        ("distinct_msd", "0"),
    ] {
        let mut invalid = rows.clone();
        invalid[7].insert(key.into(), value.into());
        assert!(analyze(&invalid, &window(1., 7.)).is_err());
    }
    for params in [
        window(1., 3.),
        window(1., 1.),
        window(f64::NAN, 4.),
        window(-1., 8.),
    ] {
        assert!(analyze(&rows, &params).is_err());
    }
}

#[test]
fn preview_reports_lag_span_and_valid_suggested_window() {
    let rows: Vec<Row> = (1..=16)
        .map(|i| {
            let t = i as f64 * 0.05;
            let c = 0.8 * t;
            let s = 1.2 * t;
            Row::from([
                ("lag_frames".into(), i.to_string()),
                ("lag_time".into(), format!("{t:.4}")),
                ("origins".into(), (40 - i).to_string()),
                ("dimensions".into(), "2".into()),
                ("cell_measure".into(), "2".into()),
                ("kbt".into(), "0.5".into()),
                ("charged_particles".into(), "2".into()),
                ("collective_msd".into(), format!("{c:.6}")),
                ("self_msd".into(), format!("{s:.6}")),
                ("distinct_msd".into(), format!("{:.6}", c - s)),
                ("collective_over_self".into(), format!("{:.12}", c / s)),
                (
                    "sigma_collective_lag".into(),
                    format!("{:.12}", c / (4. * t)),
                ),
                ("sigma_self_lag".into(), format!("{:.12}", s / (4. * t))),
            ])
        })
        .collect();
    assert!(analyze(&rows, &window(1.0, 4.0)).is_err());
    let prev = preview(&rows, &window(1.0, 4.0), "short.csv", "sha", false).unwrap();
    assert_eq!(prev.n_lags, 16);
    assert!((prev.min_lag - 0.05).abs() < 1e-9);
    assert!((prev.max_lag - 0.80).abs() < 1e-9);
    let (s_start, s_stop) = prev.suggested_window.expect("suggested window");
    assert!(s_start >= prev.min_lag && s_stop <= prev.max_lag && s_start < s_stop);
    let fit = analyze(&rows, &window(s_start, s_stop)).unwrap();
    assert!(fit["fits"][0]["n_lags"].as_u64().unwrap() >= 4);

    let short = preview(&rows[..3], &window(1.0, 4.0), "tiny.csv", "sha", false).unwrap();
    assert_eq!(short.n_lags, 3);
    assert!(short.suggested_window.is_none());
}
