//! Declarative catalog and reflection for `simulation.*` settings and typed overrides.

use serde::{Deserialize, Serialize};

use super::modes::{BarostatMode, IntegratorMode, ThermostatMode};
use super::reflection::{normalize_ident, RuntimeOverrides};
use super::schema::SimSettings;
use super::spatial::BoundaryMode;
use super::MAX_PASSES_PER_FRAME;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FiniteCheck {
    None,
    Scalar,
    Barostat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum YamlEmission {
    Always,
    Barostat,
    Tagged,
}

trait SimFieldValue {
    fn into_opt_f32(self) -> Option<f32>;
}

impl SimFieldValue for f32 {
    fn into_opt_f32(self) -> Option<f32> {
        Some(self)
    }
}

impl SimFieldValue for u32 {
    fn into_opt_f32(self) -> Option<f32> {
        Some(self as f32)
    }
}

impl SimFieldValue for Option<f32> {
    fn into_opt_f32(self) -> Option<f32> {
        self
    }
}

fn clamp_passes_per_frame(cur: u32, value: f32) -> u32 {
    let clamped = if value.is_nan() {
        cur
    } else {
        value.clamp(1.0, MAX_PASSES_PER_FRAME as f32) as u32
    };
    clamped.clamp(1, MAX_PASSES_PER_FRAME)
}

macro_rules! assign_sim_field {
    ($slot:expr, direct, $value:expr) => {
        $slot = $value
    };
    ($slot:expr, opt_direct, $value:expr) => {
        $slot = Some($value)
    };
    ($slot:expr, opt_nonneg, $value:expr) => {
        $slot = Some($value.max(0.0))
    };
    ($slot:expr, round_u32, $value:expr) => {
        // NaN and values below one stay invalid, so validation can report them.
        $slot = $value.round() as u32
    };
    ($slot:expr, nonneg_round_u32, $value:expr) => {
        $slot = $value.max(0.0).round() as u32
    };
    ($slot:expr, nonneg_u32, $value:expr) => {
        $slot = $value.max(0.0) as u32
    };
    ($slot:expr, passes_per_frame, $value:expr) => {
        $slot = clamp_passes_per_frame($slot, $value)
    };
}

macro_rules! define_sim_fields {
    (
        overridable_scalars: [
            $(
                $ov_field:ident : $ov_ty:ty => $ov_variant:ident,
                $ov_path:literal, $ov_alias:literal, $ov_set:ident, $ov_finite:ident, $ov_yaml:ident;
            )*
        ],
        non_overridable_scalars: [
            $(
                $no_field:ident : $no_ty:ty => $no_variant:ident,
                $no_path:literal, $no_alias:literal, $no_set:ident, $no_finite:ident, $no_yaml:ident;
            )*
        ],
        size_axes: [
            $(
                $ax_field:ident => $ax_variant:ident, $ax_path:literal;
            )*
        ],
        enum_overrides: [
            $(
                $en_field:ident : $en_ty:ty;
            )*
        ],
    ) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum SimField {
            $($ov_variant,)*
            $($no_variant,)*
            $($ax_variant,)*
        }

        pub(super) fn parse_sim_field(name: &str) -> Option<SimField> {
            match normalize_ident(name).as_str() {
                $($ov_alias => Some(SimField::$ov_variant),)*
                $($no_alias => Some(SimField::$no_variant),)*
                _ => None,
            }
        }

        impl SimField {
            pub(crate) const ALL: &'static [Self] = &[
                $(Self::$ov_variant,)*
                $(Self::$no_variant,)*
                $(Self::$ax_variant,)*
            ];

            pub(crate) const fn canonical_path(self) -> &'static str {
                match self {
                    $(Self::$ov_variant => $ov_path,)*
                    $(Self::$no_variant => $no_path,)*
                    $(Self::$ax_variant => $ax_path,)*
                }
            }

            /// The snake_case key under `simulation` used by serde serialization.
            pub(crate) const fn yaml_snake_key(self) -> &'static str {
                match self {
                    $(Self::$ov_variant => stringify!($ov_field),)*
                    $(Self::$no_variant => stringify!($no_field),)*
                    $(Self::$ax_variant => stringify!($ax_field),)*
                }
            }

            /// The key under `simulation` (or `simulation.size`) that holds this field in YAML.
            pub(crate) fn yaml_leaf_key(self) -> &'static str {
                let path = self.canonical_path();
                path.rsplit('.').next().unwrap_or(path)
            }

            pub(crate) const fn is_size_axis(self) -> bool {
                matches!(self, $(Self::$ax_variant)|*)
            }

            pub(crate) const fn finite_check(self) -> FiniteCheck {
                match self {
                    $(Self::$ov_variant => FiniteCheck::$ov_finite,)*
                    $(Self::$no_variant => FiniteCheck::$no_finite,)*
                    $(Self::$ax_variant => FiniteCheck::None,)*
                }
            }

            pub(crate) const fn yaml_emission(self) -> YamlEmission {
                match self {
                    $(Self::$ov_variant => YamlEmission::$ov_yaml,)*
                    $(Self::$no_variant => YamlEmission::$no_yaml,)*
                    $(Self::$ax_variant => YamlEmission::Always,)*
                }
            }
        }

        impl SimSettings {
            pub(super) fn set_field(&mut self, field: SimField, value: f32) {
                match field {
                    $(SimField::$ov_variant => assign_sim_field!(self.$ov_field, $ov_set, value),)*
                    $(SimField::$no_variant => assign_sim_field!(self.$no_field, $no_set, value),)*
                    $(SimField::$ax_variant => self.size.$ax_field = value,)*
                }
            }

            pub(crate) fn field(&self, field: SimField) -> Option<f32> {
                match field {
                    $(SimField::$ov_variant => SimFieldValue::into_opt_f32(self.$ov_field),)*
                    $(SimField::$no_variant => SimFieldValue::into_opt_f32(self.$no_field),)*
                    $(SimField::$ax_variant => Some(self.size.$ax_field),)*
                }
            }

            pub(crate) fn yaml_value(
                &self,
                field: SimField,
            ) -> serde_yaml_ng::Result<serde_yaml_ng::Value> {
                match field {
                    $(SimField::$ov_variant => serde_yaml_ng::to_value(self.$ov_field),)*
                    $(SimField::$no_variant => serde_yaml_ng::to_value(self.$no_field),)*
                    $(SimField::$ax_variant => serde_yaml_ng::to_value(self.size.$ax_field),)*
                }
            }

            pub(super) fn apply_typed_overrides(&mut self, o: &SimSettingsOverrides) {
                $(if let Some(v) = o.$ov_field { self.$ov_field = v; })*
                $(if let Some(v) = o.$en_field { self.$en_field = v; })*
                self.passes_per_frame = self.passes_per_frame.clamp(1, MAX_PASSES_PER_FRAME);
            }
        }

        #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
        pub struct SimSettingsOverrides {
            $(pub $ov_field: Option<$ov_ty>,)*
            $(pub $en_field: Option<$en_ty>,)*
        }

        impl SimSettingsOverrides {
            pub fn is_empty(&self) -> bool {
                *self == Self::default()
            }

            pub fn override_count(&self) -> usize {
                0 $(+ usize::from(self.$ov_field.is_some()))*
                  $(+ usize::from(self.$en_field.is_some()))*
            }

            /// The typed override that shares its setting with a parameter path.
            /// f64 represents both f32 and every u32 exactly, including long barostat intervals.
            pub(crate) fn value(&self, field: SimField) -> Option<f64> {
                match field {
                    $(SimField::$ov_variant => self.$ov_field.map(f64::from),)*
                    _ => None,
                }
            }

            fn clear(&mut self, field: SimField) {
                match field {
                    $(SimField::$ov_variant => self.$ov_field = None,)*
                    _ => {}
                }
            }
        }
    };
}

define_sim_fields! {
    overridable_scalars: [
        // field: Type => Variant, canonical_path, alias, set_mode, finite_check, yaml_emission;
        dt: f32 => Dt, "simulation.dT", "dt", direct, None, Always;
        max_velocity: f32 => MaxVelocity, "simulation.maxVelocity", "maxvelocity", direct, Scalar, Always;
        max_force: f32 => MaxForce, "simulation.maxForce", "maxforce", direct, Scalar, Always;
        target_velocity: f32 => TargetVelocity, "simulation.targetVelocity", "targetvelocity", direct, Scalar, Always;
        target_velocity_strength: f32 => TargetVelocityStrength, "simulation.targetVelocityStrength", "targetvelocitystrength", direct, Scalar, Always;
        passes_per_frame: u32 => PassesPerFrame, "simulation.passesPerFrame", "passesperframe", passes_per_frame, None, Always;
        langevin_gamma: f32 => LangevinGamma, "simulation.langevinGamma", "langevingamma", direct, Scalar, Always;
        target_pressure: f32 => TargetPressure, "simulation.targetPressure", "targetpressure", direct, Barostat, Barostat;
        barostat_tau: f32 => BarostatTau, "simulation.barostatTau", "barostattau", direct, Barostat, Barostat;
        compressibility: f32 => Compressibility, "simulation.compressibility", "compressibility", direct, Barostat, Barostat;
        barostat_every: u32 => BarostatEvery, "simulation.barostatEvery", "barostatevery", round_u32, None, Barostat;
        wall_sigma: f32 => WallSigma, "simulation.wallSigma", "wallsigma", direct, Scalar, Always;
        wall_epsilon: f32 => WallEpsilon, "simulation.wallEpsilon", "wallepsilon", direct, Scalar, Always;
        cutoff_r: f32 => CutoffR, "simulation.cutoffR", "cutoffr", direct, Scalar, Always;
        cutoff_d: f32 => CutoffD, "simulation.cutoffD", "cutoffd", direct, Scalar, Always;
    ],
    non_overridable_scalars: [
        count: u32 => Count, "simulation.count", "count", nonneg_round_u32, None, Always;
        init_temperature: Option<f32> => InitTemperature, "simulation.initTemperature", "inittemperature", opt_nonneg, Scalar, Always;
        thermostat_tau: f32 => ThermostatTau, "simulation.thermostatTau", "thermostattau", direct, None, Tagged;
        remove_drift: u32 => RemoveDrift, "simulation.removeDrift", "removedrift", round_u32, None, Tagged;
        force_tolerance: Option<f32> => ForceTolerance, "simulation.forceTolerance", "forcetolerance", opt_direct, None, Always;
        min_grid_size: f32 => MinGridSize, "simulation.minGridSize", "mingridsize", direct, None, Always;
        neighbor_skin: f32 => NeighborSkin, "simulation.neighborSkin", "neighborskin", direct, None, Tagged;
        conversion_rate: u32 => ConversionRate, "simulation.conversionRate", "conversionrate", nonneg_u32, None, Always;
    ],
    size_axes: [
        width => SizeX, "simulation.size.width";
        height => SizeY, "simulation.size.height";
        depth => SizeZ, "simulation.size.depth";
    ],
    enum_overrides: [
        boundary: BoundaryMode;
        integrator: IntegratorMode;
        thermostat: ThermostatMode;
        barostat: BarostatMode;
    ],
}

pub(super) fn parse_size_axis(name: &str) -> Option<SimField> {
    match normalize_ident(name).as_str() {
        "x" | "width" => Some(SimField::SizeX),
        "y" | "height" => Some(SimField::SizeY),
        "z" | "depth" => Some(SimField::SizeZ),
        _ => None,
    }
}

/// The scalar setting that a parameter path `simulation.*` names.
fn sim_field_of(path: &str) -> Option<SimField> {
    let field = path.strip_prefix("simulation.")?;
    match field.split_once('.') {
        Some((size, axis)) if normalize_ident(size) == "size" => parse_size_axis(axis),
        Some(_) => None,
        None => parse_sim_field(field),
    }
}

impl RuntimeOverrides {
    fn sim_field_param_value(&self, target: SimField) -> Option<f32> {
        // Iterate in reverse to match `apply_overrides`, where later entries in `BTreeMap` win.
        let mut entries = self.params.iter().rev();
        entries.find_map(|(path, &value)| (sim_field_of(path) == Some(target)).then_some(value))
    }

    /// Overridden `(target_velocity, target_velocity_strength)`.
    pub(super) fn thermostat_targets(&self) -> (Option<f32>, Option<f32>) {
        (
            self.sim_field_param_value(SimField::TargetVelocity)
                .or(self.sim.target_velocity),
            self.sim_field_param_value(SimField::TargetVelocityStrength)
                .or(self.sim.target_velocity_strength),
        )
    }

    /// The thermostat targets alone. A configuration that already contains all overrides still
    /// needs these, because they also take the place of an annealing schedule.
    pub fn thermostat_only(&self) -> Self {
        let mut kept = Self::default();
        (kept.sim.target_velocity, kept.sim.target_velocity_strength) = self.thermostat_targets();
        kept
    }

    /// Edits the typed settings. An entry of `params` for an edited setting is dropped, because
    /// it would win over the new value.
    pub fn edit_sim(&mut self, edit: impl FnOnce(&mut SimSettingsOverrides)) {
        let before = self.sim.clone();
        edit(&mut self.sim);
        let after = &self.sim;
        self.params.retain(|path, _| {
            sim_field_of(path).is_none_or(|field| before.value(field) == after.value(field))
        });
    }

    /// Sets a parameter and drops earlier aliases and typed edits of that setting. Removing it
    /// restores the configured value.
    pub fn set_param(&mut self, path: &str, value: f32) {
        if let Some(field) = sim_field_of(path) {
            self.sim.clear(field);
            self.params
                .retain(|key, _| key == path || sim_field_of(key) != Some(field));
        }
        self.params.insert(path.to_string(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_edit_of_a_setting_wins_and_reset_restores_the_file() {
        let base = crate::SimulationConfig::default();
        let pressure = |o: &RuntimeOverrides| base.apply_overrides(o).simulation.target_pressure;
        let path = "simulation.targetPressure";
        let mut overrides = RuntimeOverrides::default();
        overrides.set_param("simulation.dT", 0.001);
        overrides.set_param(path, 2.0);
        assert_eq!(pressure(&overrides), 2.0);
        overrides.edit_sim(|sim| sim.target_pressure = Some(3.0));
        assert_eq!(pressure(&overrides), 3.0);
        overrides.set_param(path, 4.0);
        assert_eq!(pressure(&overrides), 4.0);
        overrides.params.remove(path);
        assert_eq!(pressure(&overrides), base.simulation.target_pressure);
        overrides.set_param("simulation.passesPerFrame", 40.0);
        overrides.edit_sim(|sim| sim.passes_per_frame = Some(5));
        assert_eq!(
            base.apply_overrides(&overrides).simulation.passes_per_frame,
            5
        );
        // Other settings are left alone.
        overrides.edit_sim(|sim| sim.target_velocity = Some(1.0));
        assert_eq!(base.apply_overrides(&overrides).simulation.dt, 0.001);
    }
}
