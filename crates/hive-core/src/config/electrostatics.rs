//! Settings of the top-level `electrostatics` block.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use super::reflection::normalize_ident;
use super::schema::SimulationConfig;
use super::spatial::BoundaryMode;
use crate::electrostatics::{EwaldPlan, DEFAULT_DAMPING};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ElectrostaticsMethod {
    #[serde(alias = "Ewald")]
    Ewald,
    #[serde(alias = "reaction_field", alias = "ReactionField")]
    ReactionField,
    #[serde(
        alias = "damped_shifted_force",
        alias = "DampedShiftedForce",
        alias = "dsf"
    )]
    DampedShiftedForce,
}

impl ElectrostaticsMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ewald => "ewald",
            Self::ReactionField => "reactionField",
            Self::DampedShiftedForce => "dampedShiftedForce",
        }
    }
}

fn unit_constant() -> f32 {
    1.0
}

fn default_tolerance() -> f32 {
    1e-4
}

/// Coulomb interactions between all charged particles. An unknown key is an error, because a
/// misspelled setting would otherwise change the physics without a message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Electrostatics {
    pub method: ElectrostaticsMethod,
    /// `k_e` in reduced units: two unit charges at distance one have this energy.
    #[serde(default = "unit_constant")]
    pub constant: f32,
    /// Range of the pair term. Ewald adds the rest in reciprocal space.
    pub cutoff: f32,
    /// Ewald: RMS error of the forces, relative to the force between two typical charges at the
    /// mean spacing of the ions.
    #[serde(default = "default_tolerance")]
    pub tolerance: f32,
    /// Inverse width of the screening charges. Chosen from `tolerance` for Ewald when absent, and
    /// `1.5/cutoff` for the damped shifted force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
    /// Ewald: largest wave number along the shortest box edge, chosen from `tolerance` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kmax: Option<u32>,
    /// Reaction field: relative permittivity beyond the cutoff. Absent means a conductor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dielectric: Option<f32>,
}

/// Scalars of the block that a parameter path can reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElectrostaticsField {
    Constant,
    Cutoff,
    Tolerance,
    Alpha,
    Kmax,
    Dielectric,
}

impl ElectrostaticsField {
    const ALL: [(&'static str, Self); 6] = [
        ("constant", Self::Constant),
        ("cutoff", Self::Cutoff),
        ("tolerance", Self::Tolerance),
        ("alpha", Self::Alpha),
        ("kmax", Self::Kmax),
        ("dielectric", Self::Dielectric),
    ];

    pub(crate) fn parse(name: &str) -> Option<Self> {
        let name = normalize_ident(name);
        let found = Self::ALL.iter().find(|(key, _)| *key == name);
        found.map(|&(_, field)| field)
    }

    pub(crate) fn key(self) -> &'static str {
        let found = Self::ALL.iter().find(|&&(_, field)| field == self);
        found.map_or("", |(key, _)| key)
    }
}

impl Electrostatics {
    /// `α` of the damped shifted force.
    pub(crate) fn shifted_force_damping(&self) -> f64 {
        let default = DEFAULT_DAMPING / f64::from(self.cutoff);
        self.alpha.map_or(default, f64::from)
    }

    pub(crate) fn field(&self, field: ElectrostaticsField) -> Option<f32> {
        match field {
            ElectrostaticsField::Constant => Some(self.constant),
            ElectrostaticsField::Cutoff => Some(self.cutoff),
            ElectrostaticsField::Tolerance => Some(self.tolerance),
            ElectrostaticsField::Alpha => self.alpha,
            ElectrostaticsField::Kmax => self.kmax.map(|n| n as f32),
            ElectrostaticsField::Dielectric => self.dielectric,
        }
    }

    pub(crate) fn set_field(&mut self, field: ElectrostaticsField, value: f32) {
        match field {
            ElectrostaticsField::Constant => self.constant = value,
            ElectrostaticsField::Cutoff => self.cutoff = value,
            ElectrostaticsField::Tolerance => self.tolerance = value,
            ElectrostaticsField::Alpha => self.alpha = Some(value),
            ElectrostaticsField::Kmax => self.kmax = Some(value.max(0.0).round() as u32),
            ElectrostaticsField::Dielectric => self.dielectric = Some(value),
        }
    }
}

impl SimulationConfig {
    /// The Ewald settings, if the block asks for that method.
    pub(crate) fn ewald(&self) -> Option<&Electrostatics> {
        self.electrostatics
            .as_ref()
            .filter(|e| e.method == ElectrostaticsMethod::Ewald)
    }

    /// Checks what both engines rely on. It also runs when an engine is built without the checks
    /// of a YAML file.
    pub(crate) fn check_electrostatics(&self) -> Result<()> {
        let Some(e) = &self.electrostatics else {
            return Ok(());
        };
        let s = &self.simulation;
        let periodic = s.boundary == BoundaryMode::Periodic;
        ensure!(
            e.constant.is_finite() && e.constant > 0.0,
            "electrostatics.constant must be a positive number, got {}",
            e.constant
        );
        ensure!(
            e.cutoff.is_finite() && e.cutoff > crate::potentials::R_SAFE_MIN,
            "electrostatics.cutoff must be a positive length, got {}",
            e.cutoff
        );
        ensure!(
            e.cutoff <= s.min_grid_size,
            "electrostatics.cutoff ({}) must not exceed simulation.minGridSize ({})",
            e.cutoff,
            s.min_grid_size
        );
        ensure!(
            !periodic || 2.0 * e.cutoff < s.size.shortest_edge(s.three_dimensions),
            "electrostatics.cutoff ({}) must be below half of every periodic box edge",
            e.cutoff
        );
        let damping = e.alpha.unwrap_or(1.0);
        ensure!(
            damping.is_finite() && damping >= 0.0,
            "electrostatics.alpha must not be negative, got {damping}"
        );
        ensure!(
            e.dielectric.is_none_or(|d| d >= 1.0),
            "electrostatics.dielectric must be at least 1; leave it out for a conductor"
        );
        if e.method == ElectrostaticsMethod::Ewald {
            ensure!(
                periodic,
                "electrostatics.method ewald needs simulation.boundary Periodic; use dampedShiftedForce or reactionField in a box with walls"
            );
            ensure!(
                damping > 0.0,
                "electrostatics.alpha must be positive for ewald"
            );
            ensure!(
                e.tolerance > 0.0 && e.tolerance <= 0.1,
                "electrostatics.tolerance must be above 0 and at most 0.1, got {}",
                e.tolerance
            );
            ensure!(e.kmax != Some(0), "electrostatics.kmax must be at least 1");
            EwaldPlan::check(self, e)?;
        }
        Ok(())
    }
}
