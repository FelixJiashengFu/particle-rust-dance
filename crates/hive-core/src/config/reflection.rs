use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::electrostatics::ElectrostaticsField;
use super::param_path::{CanonicalParamPath, ThreeBodyScopeMatch};
use super::particle_field::ParticleField;
use super::schema::{ForceKind, SimSettings, SimulationConfig};
use super::sim_field::SimField;

pub use super::sim_field::SimSettingsOverrides;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveParamSpec {
    pub path: String,
    pub label: String,
    pub min: f32,
    pub max: f32,
    pub default: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeOverrides {
    pub sim: SimSettingsOverrides,
    pub params: BTreeMap<String, f32>,
}

impl RuntimeOverrides {
    pub fn is_empty(&self) -> bool {
        self.sim.is_empty() && self.params.is_empty()
    }

    pub fn clear(&mut self) {
        self.sim = SimSettingsOverrides::default();
        self.params.clear();
    }
}

enum ParamTarget<'a> {
    Simulation(SimField),
    Particle { index: usize, field: ParticleField },
    Pairwise { index: usize, param: &'a str },
    ThreeBody { index: usize, param: &'a str },
    Individual { index: usize, param: &'a str },
    Electrostatics(ElectrostaticsField),
}

impl SimSettings {
    /// Exhaustive comparison of force-affecting simulation settings.
    ///
    /// Adding any field to `SimSettings` will fail to compile here until it is explicitly
    /// classified as force-affecting or ignored.
    fn force_parameters_differ(&self, other: &Self) -> bool {
        let Self {
            size,
            boundary,
            three_dimensions,
            min_grid_size,
            neighbor_skin,
            max_force,
            compensated_drift,
            magnetic_rotation,
            wall_sigma,
            wall_epsilon,
            cutoff_r,
            cutoff_d,
            // Non-force-affecting settings (integration, thermostat, barostat, init, scheduling):
            count: _,
            conversion_rate: _,
            dt: _,
            max_velocity: _,
            target_velocity: _,
            target_velocity_strength: _,
            passes_per_frame: _,
            integrator: _,
            thermostat: _,
            langevin_gamma: _,
            thermostat_tau: _,
            remove_drift: _,
            force_tolerance: _,
            barostat: _,
            target_pressure: _,
            barostat_tau: _,
            compressibility: _,
            barostat_every: _,
            init_temperature: _,
            initial_lattice: _,
            initial_core_scale: _,
            initial_cell: _,
        } = self;

        *size != other.size
            || *boundary != other.boundary
            || *three_dimensions != other.three_dimensions
            || *min_grid_size != other.min_grid_size
            || *neighbor_skin != other.neighbor_skin
            || *max_force != other.max_force
            || *compensated_drift != other.compensated_drift
            || *magnetic_rotation != other.magnetic_rotation
            || (*wall_sigma, *wall_epsilon) != (other.wall_sigma, other.wall_epsilon)
            || (*cutoff_r, *cutoff_d) != (other.cutoff_r, other.cutoff_d)
    }
}

impl SimulationConfig {
    /// Whether replacing this configuration invalidates cached forces at fixed positions.
    ///
    /// Uses exhaustive struct destructuring on both `SimulationConfig` and `SimSettings` so
    /// newly added fields fail compilation until explicitly classified.
    pub fn force_parameters_differ(&self, other: &Self) -> bool {
        let Self {
            simulation,
            particles,
            pairwise,
            three_body,
            individual,
            electrostatics,
            // Non-force-affecting metadata and auxiliary schedules:
            name: _,
            description: _,
            annealing: _,
            reactions: _,
            bond_rules: _,
            live_params: _,
        } = self;

        simulation.force_parameters_differ(&other.simulation)
            || *particles != other.particles
            || *pairwise != other.pairwise
            || *three_body != other.three_body
            || *individual != other.individual
            || *electrostatics != other.electrostatics
    }

    pub fn apply_overrides(&self, overrides: &RuntimeOverrides) -> Self {
        let mut cfg = self.clone();
        cfg.simulation.apply_typed_overrides(&overrides.sim);
        for (path, val) in &overrides.params {
            cfg.set_param_by_path(path, *val);
        }
        cfg
    }

    /// Resolves effective `(target_velocity, target_velocity_strength)` at `step`,
    /// combining any active annealing stage with `RuntimeOverrides`.
    ///
    /// Overrides on `target_velocity` and `target_velocity_strength` are resolved
    /// independently across `overrides.params` (matching normalized `simulation.*` keys)
    /// and `overrides.sim`.
    pub fn resolve_thermostat_targets(
        &self,
        step: u64,
        overrides: &RuntimeOverrides,
    ) -> (f32, f32) {
        let (override_v2, override_strength) = overrides.thermostat_targets();
        let anneal = self.anneal_target_at_step(step);
        let target_v2 = override_v2
            .or_else(|| anneal.map(|(v2, _, _, _)| v2))
            .unwrap_or(self.simulation.target_velocity);
        let strength = override_strength
            .or_else(|| anneal.map(|(_, s, _, _)| s))
            .unwrap_or(self.simulation.target_velocity_strength);
        (target_v2, strength)
    }

    pub fn canonical_pair_param_path(pair: &[String; 2], kind: ForceKind, param: &str) -> String {
        format!(
            "interactions.{}.{}-{}.{}",
            kind.canonical_name(),
            pair[0],
            pair[1],
            param
        )
    }

    pub fn canonical_indiv_param_path(
        target: Option<&str>,
        kind: ForceKind,
        param: &str,
    ) -> String {
        format!(
            "interactions.{}.{}.{}",
            kind.canonical_name(),
            target.unwrap_or("global"),
            param
        )
    }

    pub fn canonical_sw_param_path(triplet: Option<&[String; 3]>, param: &str) -> String {
        let tgt = match triplet {
            Some([a, b, c]) => format!("{a}-{b}-{c}"),
            None => "global".to_string(),
        };
        format!(
            "interactions.{}.{}.{}",
            ForceKind::StillingerWeber.canonical_name(),
            tgt,
            param
        )
    }

    fn resolve_param_path<'a>(&self, path: &'a str) -> Option<ParamTarget<'a>> {
        let names = self.species_names();
        match CanonicalParamPath::parse(path, &names)? {
            CanonicalParamPath::Simulation(field) => Some(ParamTarget::Simulation(field)),
            CanonicalParamPath::Particle { species, field } => {
                let index = self.particles.iter().position(|s| s.name == species)?;
                Some(ParamTarget::Particle { index, field })
            }
            CanonicalParamPath::Pairwise {
                kind,
                pair: [a, b],
                param,
            } => {
                let index = self.pairwise.iter().position(|rule| {
                    rule.kind == kind
                        && ((rule.pair[0] == a && rule.pair[1] == b)
                            || (rule.pair[0] == b && rule.pair[1] == a))
                })?;
                Some(ParamTarget::Pairwise { index, param })
            }
            CanonicalParamPath::ThreeBody { kind, scope, param } => {
                let index = self.three_body.iter().position(|rule| {
                    let matches_scope = match (&scope, &rule.triplet) {
                        (ThreeBodyScopeMatch::Global, None) => true,
                        (ThreeBodyScopeMatch::Triplet(t), Some(r)) => t == r,
                        _ => false,
                    };
                    rule.kind == kind && matches_scope
                })?;
                Some(ParamTarget::ThreeBody { index, param })
            }
            CanonicalParamPath::Individual {
                kind,
                target,
                param,
            } => {
                let index = self
                    .individual
                    .iter()
                    .position(|rule| rule.kind == kind && rule.target.as_deref() == target)?;
                Some(ParamTarget::Individual { index, param })
            }
            CanonicalParamPath::Electrostatics(field) => {
                self.electrostatics.as_ref()?;
                Some(ParamTarget::Electrostatics(field))
            }
        }
    }

    pub fn set_param_by_path(&mut self, path: &str, value: f32) -> bool {
        let Some(target) = self.resolve_param_path(path) else {
            return false;
        };
        match target {
            ParamTarget::Simulation(field) => self.simulation.set_field(field, value),
            ParamTarget::Particle { index, field } => {
                self.particles[index].def.set_field(field, value);
            }
            ParamTarget::Pairwise { index, param } => {
                set_param_case_insensitive(&mut self.pairwise[index].params, param, value);
            }
            ParamTarget::ThreeBody { index, param } => {
                set_param_case_insensitive(&mut self.three_body[index].params, param, value);
            }
            ParamTarget::Individual { index, param } => {
                set_param_case_insensitive(&mut self.individual[index].params, param, value);
            }
            ParamTarget::Electrostatics(field) => {
                if let Some(settings) = &mut self.electrostatics {
                    settings.set_field(field, value);
                }
            }
        }
        true
    }

    pub fn get_param_by_path(&self, path: &str) -> Option<f32> {
        match self.resolve_param_path(path)? {
            ParamTarget::Simulation(field) => self.simulation.field(field),
            ParamTarget::Particle { index, field } => Some(self.particles[index].def.field(field)),
            ParamTarget::Pairwise { index, param } => {
                get_param_case_insensitive(&self.pairwise[index].params, param)
            }
            ParamTarget::ThreeBody { index, param } => {
                get_param_case_insensitive(&self.three_body[index].params, param)
            }
            ParamTarget::Individual { index, param } => {
                get_param_case_insensitive(&self.individual[index].params, param)
            }
            ParamTarget::Electrostatics(field) => self.electrostatics.as_ref()?.field(field),
        }
    }
}

pub fn normalize_ident(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub(super) fn get_param_opt(params: &BTreeMap<String, f32>, keys: &[&str]) -> Option<f32> {
    keys.iter()
        .find_map(|k| params.get(*k).copied())
        .or_else(|| {
            let norm_keys: Vec<String> = keys.iter().map(|k| normalize_ident(k)).collect();
            params
                .iter()
                .find(|(k, _)| norm_keys.contains(&normalize_ident(k)))
                .map(|(_, &v)| v)
        })
}

pub(super) fn get_param_any(params: &BTreeMap<String, f32>, keys: &[&str], default: f32) -> f32 {
    get_param_opt(params, keys).unwrap_or(default)
}

fn get_param_case_insensitive(params: &BTreeMap<String, f32>, key: &str) -> Option<f32> {
    if let Some(&v) = params.get(key) {
        return Some(v);
    }
    let norm = normalize_ident(key);
    params
        .iter()
        .find(|(k, _)| normalize_ident(k) == norm)
        .map(|(_, &v)| v)
}

fn set_param_case_insensitive(params: &mut BTreeMap<String, f32>, key: &str, val: f32) {
    if let Some(slot) = params.get_mut(key) {
        *slot = val;
        return;
    }
    let norm = normalize_ident(key);
    if let Some(existing_key) = params.keys().find(|k| normalize_ident(k) == norm).cloned() {
        params.insert(existing_key, val);
    } else {
        params.insert(key.to_string(), val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BoundaryMode;

    #[test]
    fn sim_settings_override_count_tracks_each_field() {
        let mut overrides = SimSettingsOverrides::default();
        assert_eq!(overrides.override_count(), 0);
        overrides.dt = Some(0.01);
        overrides.max_velocity = Some(5.0);
        overrides.boundary = Some(BoundaryMode::Periodic);
        assert_eq!(overrides.override_count(), 3);
    }
}
