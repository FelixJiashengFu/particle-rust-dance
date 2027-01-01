//! Independent double-precision energy differences for diagnosing a live
//! engine snapshot. Coefficients are packed by the same YAML layer, but no
//! engine force, neighbor-list or energy routines enter the reference.
mod coulomb;
mod differences;
mod model;
mod monitor;
mod radial;

pub use monitor::{Totals as FrameTotals, TrajectoryMonitor};

use anyhow::{ensure, Result};
use model::Model;
use serde::Serialize;
use std::collections::BTreeSet;

use crate::neighbor_range::force_limits;
use crate::potentials::PairCutoff;
use crate::{ForceKind, GpuStatsOut, ParticleSnapshot, PressureTensor, SimulationConfig};

const AXES: [&str; 3] = ["x", "y", "z"];
/// Individual coordinate checks work on large frames. The optional full
/// strain calculation is quadratic even without angular terms.
pub const DEFAULT_BULK_LIMIT: usize = 1024;

#[derive(Debug, Clone, Serialize)]
pub struct Settings {
    pub sample: usize,
    pub ids: Vec<u32>,
    pub displacement: f64,
    pub absolute: f64,
    pub relative: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sample: 8,
            ids: Vec::new(),
            displacement: 1e-4,
            absolute: 1e-4,
            relative: 5e-4,
        }
    }
}

/// Ordered from the least to the most serious finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Pass,
    Inconclusive,
    Mismatch,
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    pub component: &'static str,
    pub engine: f64,
    pub reference: f64,
    pub absolute_error: f64,
    pub tolerance: f64,
    pub uncertainty: f64,
    pub outcome: Outcome,
}

#[derive(Debug, Serialize)]
pub struct Atom {
    pub id: u32,
    pub species: String,
    pub force: Vec<Comparison>,
}

#[derive(Debug, Serialize)]
pub struct Bulk {
    pub strain: f64,
    pub energy: Comparison,
    pub virial: Comparison,
    pub pressure: Vec<Comparison>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub outcome: Outcome,
    pub step: u64,
    pub count: usize,
    pub dimensions: usize,
    pub settings: Settings,
    pub net_force: [f64; 3],
    pub near_force_cap: usize,
    pub near_velocity_cap: usize,
    pub rms_force_error: f64,
    pub max_force_error: f64,
    pub atoms: Vec<Atom>,
    pub bulk: Option<Bulk>,
    pub notes: Vec<String>,
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.sample > 0, "sample count must be positive");
        ensure!(
            self.displacement.is_finite() && self.displacement > 0.0,
            "displacement must be finite and positive"
        );
        ensure!(
            self.absolute.is_finite()
                && self.relative.is_finite()
                && self.absolute >= 0.0
                && self.relative >= 0.0
                && self.absolute + self.relative > 0.0,
            "tolerances must be finite, nonnegative and not both zero"
        );
        Ok(())
    }

    /// The same settings with a wider absolute tolerance.
    fn allowing(&self, extra: f64) -> Self {
        Self {
            absolute: self.absolute + extra,
            ..self.clone()
        }
    }

    fn selected(&self, model: &Model<'_>) -> Result<Vec<usize>> {
        let indices = &model.order;
        if self.ids.is_empty() {
            let n = self.sample.min(indices.len());
            return Ok((0..n)
                .map(|i| {
                    let index = i as u64 * (indices.len() - 1) as u64 / (n - 1).max(1) as u64;
                    indices[index as usize]
                })
                .collect());
        }
        let wanted = self.ids.iter().copied().collect::<BTreeSet<_>>();
        ensure!(
            wanted.len() == self.ids.len(),
            "a requested particle ID occurs twice"
        );
        let selected: Vec<_> = indices
            .iter()
            .copied()
            .filter(|&i| wanted.contains(&model.frame.orig_ids[i]))
            .collect();
        ensure!(
            selected.len() == wanted.len(),
            "a requested particle ID is absent from this frame"
        );
        Ok(selected)
    }

    fn compare(
        &self,
        component: &'static str,
        engine: f64,
        reference: f64,
        uncertainty: f64,
    ) -> Result<Comparison> {
        let absolute_error = (engine - reference).abs();
        let tolerance = self.absolute + self.relative * reference.abs();
        ensure!(
            [engine, reference, uncertainty, absolute_error, tolerance]
                .iter()
                .all(|x| x.is_finite()),
            "non-finite {component} reference or engine value. Check overlaps and parameters"
        );
        let outcome = if uncertainty > tolerance {
            Outcome::Inconclusive
        } else if absolute_error > tolerance {
            Outcome::Mismatch
        } else {
            Outcome::Pass
        };
        Ok(Comparison {
            component,
            engine,
            reference,
            absolute_error,
            tolerance,
            uncertainty,
            outcome,
        })
    }
}

/// The final norm can be just below the cap after rounding. Proximity alone
/// cannot establish which intermediate pair or kick was clipped.
fn near_limit(values: &[[f32; 3]], limits: impl IntoIterator<Item = f32>) -> usize {
    let near = |(v, limit): &(&[f32; 3], f32)| {
        let threshold = f64::from(*limit) * (1.0 - 1e-5);
        v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() >= threshold * threshold
    };
    values.iter().zip(limits).filter(near).count()
}

fn cap_counts(cfg: &SimulationConfig, frame: &ParticleSnapshot, doubles: bool) -> (usize, usize) {
    // The double-precision list sums in floating point, without the additional
    // ceiling imposed by the fixed-point workspace in a portable run.
    let s = &cfg.simulation;
    let (force, velocity_floor) = if doubles {
        (
            near_limit(&frame.forces, std::iter::repeat(s.max_force.max(1e-3))),
            1e-4,
        )
    } else {
        (near_limit(&frame.forces, force_limits(cfg, frame)), 1e-3)
    };
    (
        force,
        near_limit(
            &frame.velocities,
            std::iter::repeat(s.max_velocity.max(velocity_floor)),
        ),
    )
}

/// Compare selected forces with independent derivatives. Supplying the full
/// stress tensor also checks total potential, virial and the pressure tensor.
pub fn check(
    cfg: &SimulationConfig,
    frame: &ParticleSnapshot,
    stats: &GpuStatsOut,
    pressure: Option<PressureTensor>,
    settings: Settings,
) -> Result<Report> {
    let totals = (f64::from(stats.sum_pe), f64::from(stats.sum_virial));
    check_values(cfg, frame, None, totals, pressure, settings)
}

/// Check the actual integration state, including coordinates below the
/// resolution of a single-precision frame. The derivative is still computed
/// using the independent, all-pairs reference energy.
pub fn check_f64(
    sim: &crate::CpuSimulation,
    frame: &ParticleSnapshot,
    pressure: Option<PressureTensor>,
    settings: Settings,
) -> Result<Report> {
    let Some(state) = sim.precision_state() else {
        anyhow::bail!("expected cpu-f64")
    };
    let totals = sim.precision_totals().expect("cpu-f64 totals");
    ensure!(
        sim.step_count() == frame.step,
        "cpu-f64 frame is from a different step"
    );
    check_values(
        sim.config(),
        frame,
        Some(&state.particles),
        (totals.potential_energy, totals.virial),
        pressure,
        settings,
    )
}

fn check_values(
    cfg: &SimulationConfig,
    frame: &ParticleSnapshot,
    native: Option<&[crate::ParticleF64]>,
    stats: (f64, f64),
    pressure: Option<PressureTensor>,
    settings: Settings,
) -> Result<Report> {
    settings.validate()?;
    let model = Model::new(cfg, frame, native)?;
    let mut notes = Vec::new();
    if cfg
        .pairwise
        .iter()
        .any(|r| r.kind == ForceKind::TersoffSimple)
    {
        notes.push("tersoff_simple omits coordination derivatives. Use tersoff_conservative for a gradient model.".into());
    }
    if native.is_none()
        && model
            .pairs
            .iter()
            .any(|p| PairCutoff::from_entry(p) == PairCutoff::Unbounded)
    {
        notes.push("The reference includes all minimum-image pairs. The engine can miss unbounded tails outside its neighbor cells. Consider a smooth finite cutoff.".into());
    }
    if !cfg.individual.is_empty() || cfg.simulation.boundary == crate::BoundaryMode::SoftWall {
        notes.push("The net force includes fields and walls. Strain derivatives use internal interactions only.".into());
    }
    let (near_force_cap, near_velocity_cap) = cap_counts(cfg, frame, native.is_some());
    if near_force_cap > 0 || near_velocity_cap > 0 {
        notes.push(format!(
            "{near_force_cap} particles at or near the force limit and {near_velocity_cap} at or near maxVelocity. Check the initial spacing and time step. The reference does not clip forces."
        ));
    }
    let coulomb = model.coulomb.as_ref();
    let (force_error, virial_error) = coulomb.map_or((0.0, 0.0), |c| c.admitted_errors(cfg));
    let force_settings = settings.allowing(4.0 * force_error);
    let bulk_settings = settings.allowing(10.0 * virial_error);
    if force_error > 0.0 {
        notes.push(format!(
            "electrostatics.tolerance admits an RMS force error of {force_error:.1e}. The comparison allows {:.1e} for forces and {:.1e} for the virial in addition to its own tolerance. Decrease electrostatics.tolerance for a sharper check.",
            4.0 * force_error,
            10.0 * virial_error
        ));
    }
    let mut atoms = Vec::new();
    for i in settings.selected(&model)? {
        atoms.push(Atom {
            id: frame.orig_ids[i],
            species: cfg.particles[frame.types[i] as usize].name.clone(),
            force: differences::atom(&model, i, &force_settings)?,
        });
    }
    let bulk = pressure
        .map(|tensor| differences::bulk(&model, &settings, &bulk_settings, stats, tensor))
        .transpose()?;
    if bulk.is_none() {
        notes.push(
            "Only selected forces were checked. Energy, virial and pressure were not tested."
                .into(),
        );
    }
    let mut net_force = [0.0; 3];
    for &i in &model.order {
        for (sum, x) in net_force.iter_mut().zip(model.force(i)) {
            *sum += x;
        }
    }
    let forces = atoms.iter().flat_map(|atom| &atom.force);
    let max_force_error = forces.clone().map(|c| c.absolute_error).fold(0.0, f64::max);
    let rms_force_error = forces
        .clone()
        .fold(0.0_f64, |a, c| a.hypot(c.absolute_error))
        / ((atoms.len() * model.axes) as f64).sqrt();
    let no_signal = forces
        .clone()
        .all(|c| c.reference.abs().max(c.engine.abs()) <= settings.absolute);
    if no_signal {
        notes.push("Every sampled force is at or below the absolute tolerance. Check a displaced or later frame.".into());
    }
    let comparisons = forces.chain(
        bulk.iter()
            .flat_map(|b| [&b.energy, &b.virial].into_iter().chain(&b.pressure)),
    );
    let initial = if no_signal {
        Outcome::Inconclusive
    } else {
        Outcome::Pass
    };
    let outcome = comparisons.fold(initial, |worst, c| worst.max(c.outcome));
    Ok(Report {
        outcome,
        step: frame.step,
        count: frame.len(),
        dimensions: model.axes,
        settings,
        net_force,
        near_force_cap,
        near_velocity_cap,
        rms_force_error,
        max_force_error,
        atoms,
        bulk,
        notes,
    })
}
