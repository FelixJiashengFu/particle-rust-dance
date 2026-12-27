use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::bonds::BondRule;
use super::electrostatics::Electrostatics;
use super::modes::{
    is_default_barostat_every, is_default_barostat_tau, is_default_compressibility,
    is_default_pressure, is_default_thermostat_tau, BarostatMode, IntegratorMode, ThermostatMode,
    DEFAULT_BAROSTAT_EVERY, DEFAULT_BAROSTAT_TAU, DEFAULT_COMPRESSIBILITY, DEFAULT_THERMOSTAT_TAU,
};
use super::reflection::{normalize_ident, LiveParamSpec};
use super::spatial::{BoundaryMode, BoxSize};

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}
fn is_off(value: &u32) -> bool {
    *value == 0
}
fn default_true() -> bool {
    true
}
fn default_anneal_strength() -> f32 {
    3.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimSettings {
    pub count: u32,
    #[serde(alias = "conversionRate")]
    pub conversion_rate: u32,
    #[serde(alias = "minGridSize")]
    pub min_grid_size: f32,
    /// Extra range of the stored neighbor list. Zero searches the cell grid at every step and
    /// keeps the rounding of earlier versions. Without reactions the trajectory does not depend on
    /// a positive value.
    #[serde(alias = "neighborSkin", skip_serializing_if = "is_zero")]
    pub neighbor_skin: f32,
    #[serde(alias = "dT")]
    pub dt: f32,
    #[serde(alias = "maxVelocity")]
    pub max_velocity: f32,
    #[serde(alias = "maxForce")]
    pub max_force: f32,
    #[serde(alias = "targetVelocity")]
    pub target_velocity: f32,
    #[serde(alias = "targetVelocityStrength")]
    pub target_velocity_strength: f32,
    #[serde(alias = "threeDimensions")]
    pub three_dimensions: bool,
    #[serde(alias = "passesPerFrame")]
    pub passes_per_frame: u32,
    pub size: BoxSize,
    pub boundary: BoundaryMode,
    pub integrator: IntegratorMode,
    pub thermostat: ThermostatMode,
    #[serde(alias = "langevinGamma")]
    pub langevin_gamma: f32,
    /// Relaxation time of the kinetic energy with `thermostat: velocityRescale`.
    #[serde(
        alias = "thermostatTau",
        skip_serializing_if = "is_default_thermostat_tau"
    )]
    pub thermostat_tau: f32,
    /// Steps between two removals of the motion of the centre of mass. Zero never removes it.
    #[serde(alias = "removeDrift", skip_serializing_if = "is_off")]
    pub remove_drift: u32,
    /// `integrator: fire` stops at the first configuration whose largest force on a particle is
    /// not above this.
    #[serde(alias = "forceTolerance", skip_serializing_if = "Option::is_none")]
    pub force_tolerance: Option<f32>,
    /// Constant-pressure control. Defaults are left out of saved files, so fixed-volume
    /// configurations serialize as they did before barostats existed.
    #[serde(skip_serializing_if = "BarostatMode::is_none")]
    pub barostat: BarostatMode,
    /// Pressure imposed by the barostat, in reduced units.
    #[serde(alias = "targetPressure", skip_serializing_if = "is_default_pressure")]
    pub target_pressure: f32,
    /// Volume relaxation time when `compressibility` matches the fluid.
    #[serde(alias = "barostatTau", skip_serializing_if = "is_default_barostat_tau")]
    pub barostat_tau: f32,
    /// Estimated isothermal compressibility. It sets the pace of volume moves, not their result.
    #[serde(skip_serializing_if = "is_default_compressibility")]
    pub compressibility: f32,
    /// Steps between volume moves.
    #[serde(
        alias = "barostatEvery",
        skip_serializing_if = "is_default_barostat_every"
    )]
    pub barostat_every: u32,
    #[serde(alias = "wallSigma")]
    pub wall_sigma: f32,
    #[serde(alias = "wallEpsilon")]
    pub wall_epsilon: f32,
    #[serde(alias = "initTemperature")]
    pub init_temperature: Option<f32>,
    /// Start from cell centres of an n^d grid, with seeded velocities and species.
    #[serde(alias = "initialLattice", skip_serializing_if = "std::ops::Not::not")]
    pub initial_lattice: bool,
    /// Reject random placements closer than this multiple of the pair's
    /// repulsive diameter. An absent value preserves legacy seeded starts.
    #[serde(alias = "initialCoreScale", skip_serializing_if = "Option::is_none")]
    pub initial_core_scale: Option<f32>,
    /// Accumulate sub-ULP displacements for both wrapped and continuous coordinates.
    #[serde(alias = "compensatedDrift", skip_serializing_if = "std::ops::Not::not")]
    pub compensated_drift: bool,
    /// Integrate the Lorentz force as a rotation during each drift.
    #[serde(alias = "magneticRotation", skip_serializing_if = "std::ops::Not::not")]
    pub magnetic_rotation: bool,
    /// An optional repeated basis, placed before sampling the initial velocities.
    #[serde(alias = "initialCell", skip_serializing_if = "Option::is_none")]
    pub initial_cell: Option<super::InitialCell>,
    #[serde(alias = "cutoffR")]
    pub cutoff_r: f32,
    #[serde(alias = "cutoffD")]
    pub cutoff_d: f32,
}

impl SimSettings {
    /// Whether forces come from a neighbor list that is kept over several steps.
    pub fn uses_neighbor_list(&self) -> bool {
        self.neighbor_skin > 0.0
    }

    pub(crate) fn lattice_side(&self) -> anyhow::Result<Option<usize>> {
        if let Some(scale) = self.initial_core_scale {
            anyhow::ensure!(
                scale.is_finite() && scale > 0.0,
                "simulation.initialCoreScale must be finite and positive"
            );
            anyhow::ensure!(!self.initial_lattice && self.initial_cell.is_none(),
                "simulation.initialCoreScale applies to random starts only. Remove initialLattice or initialCell");
        }
        if !self.initial_lattice {
            return Ok(None);
        }
        let n = f64::from(self.count);
        let side = if self.three_dimensions {
            n.cbrt()
        } else {
            n.sqrt()
        }
        .round() as u64;
        let power = if self.three_dimensions { 3 } else { 2 };
        anyhow::ensure!(side > 0 && side.pow(power) == u64::from(self.count),
            "simulation.initialLattice needs a positive perfect square (2D) or cube (3D) particle count");
        Ok(Some(side as usize))
    }
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            count: 1000,
            conversion_rate: 100,
            min_grid_size: 5.0,
            neighbor_skin: 0.0,
            dt: 0.002,
            max_velocity: 20.0,
            max_force: 100_000.0,
            target_velocity: 0.0,
            target_velocity_strength: 0.0,
            three_dimensions: false,
            passes_per_frame: 50,
            size: BoxSize::default(),
            boundary: BoundaryMode::default(),
            integrator: IntegratorMode::default(),
            thermostat: ThermostatMode::default(),
            langevin_gamma: 1.0,
            thermostat_tau: DEFAULT_THERMOSTAT_TAU,
            remove_drift: 0,
            force_tolerance: None,
            barostat: BarostatMode::default(),
            target_pressure: 0.0,
            barostat_tau: DEFAULT_BAROSTAT_TAU,
            compressibility: DEFAULT_COMPRESSIBILITY,
            barostat_every: DEFAULT_BAROSTAT_EVERY,
            wall_sigma: 5.0,
            wall_epsilon: 0.0001,
            init_temperature: None,
            initial_lattice: false,
            initial_core_scale: None,
            compensated_drift: false,
            magnetic_rotation: false,
            initial_cell: None,
            cutoff_r: 3.0,
            cutoff_d: 0.2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionDef {
    #[serde(alias = "type")]
    pub target_type: String,
    #[serde(default)]
    pub chance: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleDef {
    pub color: String,
    pub radius: f32,
    pub distribution: f32,
    pub mass: f32,
    pub charge: f32,
    #[serde(alias = "convertTo")]
    pub convert_to: Option<ConversionDef>,
}

impl Default for ParticleDef {
    fn default() -> Self {
        Self {
            color: "ffffff".to_string(),
            radius: 1.5,
            distribution: 1.0,
            mass: 1.0,
            charge: 0.0,
            convert_to: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeciesSpec {
    pub name: String,
    #[serde(flatten)]
    pub def: ParticleDef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnealStage {
    #[serde(default)]
    pub name: String,
    #[serde(alias = "durationSteps")]
    pub duration_steps: u64,
    #[serde(alias = "startTargetV2", alias = "startTargetVelocity")]
    pub start_target_v2: f32,
    #[serde(alias = "endTargetV2", alias = "endTargetVelocity")]
    pub end_target_v2: f32,
    #[serde(default = "default_anneal_strength")]
    pub strength: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionDef {
    pub reactants: [String; 2],
    pub products: [String; 2],
    pub cutoff: f32,
    pub probability: f32,
    #[serde(alias = "energyBarrier", default)]
    pub energy_barrier: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ForceKind {
    // Radial interactions, including coordination-dependent bond orders.
    LennardJones,
    Morse,
    TersoffSimple,
    TersoffConservative,
    Yukawa,
    Wca,
    Buckingham,
    Harmonic,
    Mie,
    Gaussian,
    /// Metals: pair repulsion and an embedding energy that depends on the density around an atom.
    SuttonChen,
    // 1 true three-body angular potential
    StillingerWeber,
    // 5 individual / external forces
    Gravity,
    ElectricField,
    MagneticField,
    Vortex,
    HarmonicTrap,
}

impl ForceKind {
    pub fn is_pairwise(self) -> bool {
        !self.is_three_body() && !self.is_individual()
    }

    pub fn is_three_body(self) -> bool {
        matches!(self, Self::StillingerWeber)
    }

    pub fn is_individual(self) -> bool {
        matches!(
            self,
            Self::Gravity
                | Self::ElectricField
                | Self::MagneticField
                | Self::Vortex
                | Self::HarmonicTrap
        )
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::LennardJones => "lennardJones",
            Self::Morse => "morse",
            Self::TersoffSimple => "tersoff_simple",
            Self::TersoffConservative => "tersoff_conservative",
            Self::Yukawa => "yukawa",
            Self::Wca => "wca",
            Self::Buckingham => "buckingham",
            Self::Harmonic => "harmonic",
            Self::Mie => "mie",
            Self::Gaussian => "gaussian",
            Self::SuttonChen => "suttonChen",
            Self::StillingerWeber => "stillinger_weber",
            Self::Gravity => "gravity",
            Self::ElectricField => "electric_field",
            Self::MagneticField => "magnetic_field",
            Self::Vortex => "vortex",
            Self::HarmonicTrap => "harmonic_trap",
        }
    }

    pub const YAML_ALIASES: &[(&'static str, Self)] = &[
        ("lennardjones", Self::LennardJones),
        ("lj", Self::LennardJones),
        ("morse", Self::Morse),
        ("tersoffsimple", Self::TersoffSimple),
        ("tersoff", Self::TersoffSimple),
        ("tersoffconservative", Self::TersoffConservative),
        ("yukawa", Self::Yukawa),
        ("coulomb", Self::Yukawa),
        ("wca", Self::Wca),
        ("weekschandlerandersen", Self::Wca),
        ("buckingham", Self::Buckingham),
        ("harmonic", Self::Harmonic),
        ("spring", Self::Harmonic),
        ("mie", Self::Mie),
        ("gaussian", Self::Gaussian),
        ("suttonchen", Self::SuttonChen),
        ("finnissinclair", Self::SuttonChen),
        ("stillingerweber", Self::StillingerWeber),
        ("sw", Self::StillingerWeber),
        ("gravity", Self::Gravity),
        ("constantforce", Self::Gravity),
        ("electricfield", Self::ElectricField),
        ("electric", Self::ElectricField),
        ("magneticfield", Self::MagneticField),
        ("magnetic", Self::MagneticField),
        ("vortex", Self::Vortex),
        ("harmonictrap", Self::HarmonicTrap),
        ("trap", Self::HarmonicTrap),
    ];

    pub fn from_yaml_name(raw: &str) -> Option<Self> {
        let norm = normalize_ident(raw);
        Self::YAML_ALIASES
            .iter()
            .find_map(|&(alias, kind)| (alias == norm).then_some(kind))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseForceRule {
    pub pair: [String; 2],
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeBodyForceRule {
    #[serde(default)]
    pub triplet: Option<[String; 3]>,
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndividualForceRule {
    #[serde(default)]
    pub target: Option<String>,
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SimulationConfig {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub simulation: SimSettings,
    #[serde(default)]
    pub particles: Vec<SpeciesSpec>,
    #[serde(default)]
    pub pairwise: Vec<PairwiseForceRule>,
    #[serde(default)]
    pub three_body: Vec<ThreeBodyForceRule>,
    #[serde(default)]
    pub individual: Vec<IndividualForceRule>,
    #[serde(default)]
    pub annealing: Vec<AnnealStage>,
    #[serde(default)]
    pub reactions: Vec<ReactionDef>,
    #[serde(default)]
    pub bond_rules: Vec<BondRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electrostatics: Option<Electrostatics>,
    #[serde(default)]
    pub live_params: Vec<LiveParamSpec>,
}

impl SimulationConfig {
    pub fn species_count(&self) -> usize {
        self.particles.len()
    }

    pub fn species_names(&self) -> Vec<String> {
        self.particles.iter().map(|s| s.name.clone()).collect()
    }

    pub fn species_index(&self, name: &str) -> Option<usize> {
        self.particles.iter().position(|s| s.name == name)
    }

    pub fn species_def(&self, idx: usize) -> Option<&ParticleDef> {
        self.particles.get(idx).map(|s| &s.def)
    }

    /// Evaluates active annealing stage at `step`, returning `(target_v2, strength, stage_index, progress_0_1)`.
    pub fn anneal_target_at_step(&self, step: u64) -> Option<(f32, f32, usize, f32)> {
        let mut elapsed = 0u64;
        let mut last_enabled: Option<(usize, &AnnealStage)> = None;
        for (idx, stage) in self.annealing.iter().enumerate() {
            if !stage.enabled || stage.duration_steps == 0 {
                continue;
            }
            last_enabled = Some((idx, stage));
            let end = elapsed.saturating_add(stage.duration_steps);
            if step < end {
                let t = (step - elapsed) as f32 / stage.duration_steps as f32;
                let v2 = stage.start_target_v2 + (stage.end_target_v2 - stage.start_target_v2) * t;
                return Some((v2, stage.strength, idx, t));
            }
            elapsed = end;
        }
        last_enabled.map(|(idx, s)| (s.end_target_v2, s.strength, idx, 1.0))
    }

    /// Returns whether chemical reactions / spontaneous conversions should run after `completed_step`.
    ///
    /// A `conversion_rate` of `0` disables reactions completely.
    #[inline]
    pub fn should_run_reactions_at_step(&self, completed_step: u64) -> bool {
        should_run_reactions(completed_step, self.simulation.conversion_rate)
    }
}

/// Returns whether chemical reactions / spontaneous conversions should run after `completed_step`.
///
/// A `conversion_rate` of `0` disables reactions completely.
#[inline]
pub fn should_run_reactions(completed_step: u64, conversion_rate: u32) -> bool {
    conversion_rate > 0
        && completed_step > 0
        && completed_step.is_multiple_of(u64::from(conversion_rate))
}
