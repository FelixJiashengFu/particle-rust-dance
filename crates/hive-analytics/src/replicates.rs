//! Multi-replicate trajectory validation, plateau windowing, and scalar aggregation.
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::Serialize;

use crate::trajectory::Trajectory;

/// Summary statistics for a scalar observable aggregated across replicates.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScalarAggregate {
    pub n: usize,
    pub mean: Option<f64>,
    pub sd: Option<f64>,
    pub sem: Option<f64>,
}

/// Metadata describing the lag-grid plateau window used to average lag-dependent estimators.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlateauWindow {
    pub rule: &'static str,
    pub lag_frames_min: usize,
    pub lag_frames_max: usize,
    pub lag_time_min: f64,
    pub lag_time_max: f64,
    pub points: usize,
}

/// Validated metadata shared across a set of replicate trajectories.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedReplicates {
    pub dimensions: usize,
    pub species: Vec<String>,
    pub lag_grid: Option<(usize, f64)>,
}

/// Reference measurements for validating one replicate at a time. No particle
/// coordinates or trajectory frames survive a call to [`Self::observe`].
pub struct ReplicateValidator {
    require_lag_grid: bool,
    max_lag: Option<usize>,
    reference: Option<ValidatedReplicates>,
    counts: Vec<usize>,
    cell: glam::DVec3,
}

impl ReplicateValidator {
    pub fn new(require_lag_grid: bool, max_lag: Option<usize>) -> Self {
        Self {
            require_lag_grid,
            max_lag,
            reference: None,
            counts: Vec::new(),
            cell: glam::DVec3::ZERO,
        }
    }

    /// Check dimensions, active box edges, population of each species and optional lag grid.
    /// Particle IDs and row order need not agree across independent runs.
    pub fn observe(&mut self, path: &Path, traj: &Trajectory) -> Result<&ValidatedReplicates> {
        let display_path = path.display();
        let mut composition = BTreeMap::new();
        for (_, name) in &traj.identities {
            *composition.entry(name.as_str()).or_insert(0usize) += 1;
        }
        match &self.reference {
            None => {
                let lag_grid = self
                    .require_lag_grid
                    .then(|| traj.lag_grid(self.max_lag))
                    .transpose()?;
                self.counts = composition.values().copied().collect();
                self.cell = traj.cell;
                self.reference = Some(ValidatedReplicates {
                    dimensions: traj.dimensions,
                    species: composition.keys().map(|name| (*name).to_owned()).collect(),
                    lag_grid,
                });
            }
            Some(reference) => {
                let ref_dim = reference.dimensions;
                ensure!(
                    traj.dimensions == ref_dim,
                    "dimension mismatch in {display_path}: expected {ref_dim}, found {}",
                    traj.dimensions
                );
                ensure!(
                    composition
                        .keys()
                        .copied()
                        .eq(reference.species.iter().map(String::as_str)),
                    "species set mismatch in {display_path}: expected {:?}, found {:?}",
                    reference.species,
                    composition.keys()
                );
                ensure!(
                    composition.values().eq(&self.counts),
                    "composition mismatch in {display_path}: expected {:?} counts {:?}, found {:?}",
                    reference.species,
                    self.counts,
                    composition
                );
                ensure!(
                    self.cell
                        .to_array()
                        .iter()
                        .zip(traj.cell.to_array())
                        .take(ref_dim)
                        .all(|(&a, b)| a == b),
                    "cell mismatch in {display_path}: expected {:?}, found {:?}",
                    self.cell,
                    traj.cell
                );
                if let Some((ref_max, ref_dt)) = reference.lag_grid {
                    let (m, dt) = traj
                        .lag_grid(self.max_lag)
                        .with_context(|| format!("invalid lag grid in {display_path}"))?;
                    ensure!(
                        m == ref_max && (dt - ref_dt).abs() <= 2e-8 + 1e-5 * ref_dt,
                        "lag grid mismatch in {display_path}: expected (max_lag={ref_max}, dt={ref_dt}), found (max_lag={m}, dt={dt})"
                    );
                }
            }
        }
        Ok(self
            .reference
            .as_ref()
            .expect("reference initialized above"))
    }

    pub fn finish(self) -> Result<ValidatedReplicates> {
        self.reference
            .context("at least one trajectory is required")
    }
}

/// Validates dimensions, fixed cell, species counts and, when requested, a
/// common lag grid within `2e-8 + 1e-5 * ref_dt`.
pub fn validate_replicates<P: AsRef<Path>>(
    replicates: &[(P, Trajectory)],
    require_lag_grid: bool,
    max_lag: Option<usize>,
) -> Result<ValidatedReplicates> {
    let mut validator = ReplicateValidator::new(require_lag_grid, max_lag);
    for (path, traj) in replicates {
        validator.observe(path.as_ref(), traj)?;
    }
    validator.finish()
}

/// Default plateau fit window: upper half of the positive lag grid (`len / 2 .. len`).
pub fn plateau_range(len: usize) -> Range<usize> {
    if len == 0 {
        0..0
    } else {
        (len / 2)..len
    }
}

/// Builds plateau-window metadata for a positive lag grid of length `max_lag` with step `dt`.
pub fn plateau_window_info(max_lag: usize, dt: f64) -> Option<PlateauWindow> {
    if max_lag == 0 {
        return None;
    }
    let range = plateau_range(max_lag);
    let lag_frames_min = range.start + 1;
    let lag_frames_max = range.end;
    Some(PlateauWindow {
        rule: "upper_half_of_lag_grid",
        lag_frames_min,
        lag_frames_max,
        lag_time_min: lag_frames_min as f64 * dt,
        lag_time_max: lag_frames_max as f64 * dt,
        points: range.len(),
    })
}

/// Computes the arithmetic mean of all `Some(v)` entries where `v.is_finite()`.
pub fn mean_finite(values: &[Option<f64>]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in values.iter().flatten().copied() {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    (count > 0).then_some(sum / count as f64)
}

/// Aggregates finite scalar values across replicates for each requested key, computing
/// count `n`, `mean`, sample standard deviation `sd` (for `n >= 2`), and standard error `sem`.
pub fn aggregate_scalars<'a, I>(
    keys: &[&str],
    replicate_scalars: I,
) -> BTreeMap<String, ScalarAggregate>
where
    I: IntoIterator<Item = &'a BTreeMap<String, Option<f64>>>,
{
    let maps: Vec<&BTreeMap<String, Option<f64>>> = replicate_scalars.into_iter().collect();
    let mut summary = BTreeMap::new();
    for &key in keys {
        let vals: Vec<f64> = maps
            .iter()
            .filter_map(|scalars| scalars.get(key).copied().flatten())
            .filter(|v| v.is_finite())
            .collect();
        let n = vals.len();
        let mean = (n >= 1).then(|| vals.iter().sum::<f64>() / n as f64);
        let (sd, sem) = if let (Some(m), true) = (mean, n >= 2) {
            let var = vals.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
            let s = var.sqrt();
            (Some(s), Some(s / (n as f64).sqrt()))
        } else {
            (None, None)
        };
        summary.insert(key.to_string(), ScalarAggregate { n, mean, sd, sem });
    }
    summary
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::trajectory::Frame;

    fn make_traj(dimensions: usize, species: &[&str], times: &[f64]) -> Trajectory {
        Trajectory {
            dimensions,
            cell: DVec3::new(10.0, 10.0, if dimensions == 3 { 10.0 } else { 1.0 }),
            identities: species
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u64, (*s).to_owned()))
                .collect(),
            frames: times
                .iter()
                .enumerate()
                .map(|(idx, &time)| Frame {
                    step: idx as u64 * 10,
                    time,
                    positions: vec![DVec3::ZERO; species.len()],
                    velocities: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn validate_replicates_accepts_matching_and_rejects_mismatches() {
        let t1 = make_traj(2, &["A", "B"], &[0.0, 0.5, 1.0, 1.5]);
        let t2 = make_traj(2, &["B", "A"], &[0.0, 0.5, 1.0, 1.5]);
        let validated = validate_replicates(&[("r1.xyz", t1), ("r2.xyz", t2)], true, Some(2))
            .expect("matching replicates");
        assert_eq!(validated.dimensions, 2);
        assert_eq!(validated.species, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(validated.lag_grid, Some((2, 0.5)));

        // Empty replicates rejected
        let empty: Vec<(&str, Trajectory)> = Vec::new();
        assert!(validate_replicates(&empty, false, None).is_err());

        // Dimension mismatch
        let d2 = make_traj(2, &["A"], &[0.0, 1.0]);
        let d3 = make_traj(3, &["A"], &[0.0, 1.0]);
        let err = validate_replicates(&[("a.xyz", d2), ("b.xyz", d3)], false, None).unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"));

        // Species mismatch
        let sa = make_traj(2, &["A"], &[0.0, 1.0]);
        let sb = make_traj(2, &["B"], &[0.0, 1.0]);
        let err = validate_replicates(&[("a.xyz", sa), ("b.xyz", sb)], false, None).unwrap_err();
        assert!(err.to_string().contains("species set mismatch"));

        // Lag-grid dt mismatch
        let g1 = make_traj(2, &["A"], &[0.0, 0.5, 1.0]);
        let g2 = make_traj(2, &["A"], &[0.0, 1.0, 2.0]);
        let err = validate_replicates(&[("a.xyz", g1), ("b.xyz", g2)], true, Some(1)).unwrap_err();
        assert!(err.to_string().contains("lag grid mismatch"));
    }

    #[test]
    fn plateau_range_and_window_info() {
        assert_eq!(plateau_range(0), 0..0);
        assert_eq!(plateau_range(1), 0..1);
        assert_eq!(plateau_range(4), 2..4);
        assert_eq!(plateau_range(5), 2..5);

        assert!(plateau_window_info(0, 0.5).is_none());
        let pw = plateau_window_info(4, 0.5).expect("plateau window");
        assert_eq!(pw.rule, "upper_half_of_lag_grid");
        assert_eq!(pw.lag_frames_min, 3);
        assert_eq!(pw.lag_frames_max, 4);
        assert!((pw.lag_time_min - 1.5).abs() < 1e-12);
        assert!((pw.lag_time_max - 2.0).abs() < 1e-12);
        assert_eq!(pw.points, 2);
    }

    #[test]
    fn mean_finite_filters_non_finite_and_none() {
        assert_eq!(mean_finite(&[]), None);
        assert_eq!(
            mean_finite(&[None, Some(f64::NAN), Some(f64::INFINITY)]),
            None
        );
        let m = mean_finite(&[Some(2.0), None, Some(f64::NAN), Some(4.0)]).unwrap();
        assert!((m - 3.0).abs() < 1e-12);
    }

    #[test]
    fn aggregate_scalars_handles_zero_one_and_multiple_replicates() {
        let mut r1 = BTreeMap::new();
        r1.insert("a".to_string(), Some(2.0));
        r1.insert("b".to_string(), Some(5.0));
        r1.insert("c".to_string(), None);

        let mut r2 = BTreeMap::new();
        r2.insert("a".to_string(), Some(4.0));
        r2.insert("b".to_string(), Some(f64::NAN));
        r2.insert("c".to_string(), None);

        let agg = aggregate_scalars(&["a", "b", "c"], &[r1, r2]);
        let a = &agg["a"];
        assert_eq!(a.n, 2);
        assert!((a.mean.unwrap() - 3.0).abs() < 1e-12);
        assert!((a.sd.unwrap() - 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((a.sem.unwrap() - 1.0).abs() < 1e-12);

        let b = &agg["b"];
        assert_eq!(b.n, 1);
        assert_eq!(b.mean, Some(5.0));
        assert_eq!(b.sd, None);
        assert_eq!(b.sem, None);

        let c = &agg["c"];
        assert_eq!(c.n, 0);
        assert_eq!(c.mean, None);
        assert_eq!(c.sd, None);
        assert_eq!(c.sem, None);
    }
}

#[cfg(test)]
mod composition_tests {
    use super::*;
    use glam::DVec3;

    fn replica(species: &[&str], width: f64) -> Trajectory {
        Trajectory {
            dimensions: 2,
            cell: DVec3::new(width, 10., 1.),
            identities: species
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u64, s.to_string()))
                .collect(),
            frames: Vec::new(),
        }
    }

    #[test]
    fn same_names_do_not_make_different_mixtures_or_cells_replicates() {
        for (other, message) in [
            (replica(&["A", "B", "B"], 10.), "composition mismatch"),
            (replica(&["A", "A", "B"], 12.), "cell mismatch"),
        ] {
            let inputs = [
                ("first.xyz", replica(&["A", "A", "B"], 10.)),
                ("other.xyz", other),
            ];
            let err = validate_replicates(&inputs, false, None)
                .unwrap_err()
                .to_string();
            assert!(err.contains(message) && err.contains("other.xyz"), "{err}");
        }
    }
}
