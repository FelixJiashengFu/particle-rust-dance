//! Unified internal CPU backend trait and dispatch enum encapsulating f32 (`Grid`, `Sparse`,
//! `Direct`) and f64 (`F64`, `Yoshida4`) engines behind one compiler-checked boundary.
#![forbid(unsafe_code)]

use crate::barostat::BarostatCounts;
use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::dynamics::EnergyExchange;
use crate::fire::Minimization;
use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, ParticleGpu};
use crate::state::{EngineState, ParticleSnapshot, PrecisionState};
use crate::stress::PressureTensor;
use crate::yaml_compat::OverrideUpdateError;

use super::precision::{F64Sim, PrecisionTotals};
use super::{BrushState, CpuEngine, F32Sim};

/// Unified lifecycle, stepping, observation, and checkpoint interface for CPU simulation backends.
/// Adding a method here forces compiler-checked coverage for both f32 and f64 engines.
pub(super) trait CpuBackendOps {
    fn engine(&self) -> CpuEngine;
    fn config(&self) -> &SimulationConfig;
    fn base_config(&self) -> &SimulationConfig;
    fn set_base_config(&mut self, config: SimulationConfig);
    fn particle_count(&self) -> u32;
    fn step_count(&self) -> u64;
    fn sim_time(&self) -> f64;
    fn set_clock(&mut self, step: u64, sim_time: f64);
    fn set_brush(&mut self, brush: BrushState);
    fn advance_empty_step(&mut self);
    fn step_one(&mut self);
    fn post_step(&mut self);
    fn finish_batch(&mut self);
    fn update_overrides(&mut self, overrides: &RuntimeOverrides)
        -> Result<(), OverrideUpdateError>;
    fn try_reload_config(&mut self, config: &SimulationConfig, seed: u64) -> anyhow::Result<()>;
    fn stats(&self) -> GpuStatsOut;
    fn snapshot(&self) -> ParticleSnapshot;
    fn pressure_tensor(&self) -> PressureTensor;
    fn engine_state(&self) -> EngineState;
    fn display_state(&self) -> EngineState;
    fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()>;
    fn evaluate_live_frame(&mut self, state: &EngineState) -> anyhow::Result<EngineState>;
    fn apply_live_state(
        &mut self,
        base: &SimulationConfig,
        overrides: &RuntimeOverrides,
        state: EngineState,
    );
    fn neighbor_list_builds(&self) -> Option<u64>;
    fn energy_exchange(&self) -> Option<EnergyExchange>;
    fn conserved_energy(&self) -> Option<f64>;
    fn barostat_counts(&self) -> BarostatCounts;
    fn minimization(&self) -> Option<Minimization>;
    fn finish_device_events(&mut self);
    fn precision_state(&self) -> Option<&PrecisionState>;
    fn precision_totals(&self) -> Option<PrecisionTotals>;
    fn switch_precision_engine(&mut self, engine: CpuEngine) -> anyhow::Result<()>;
    fn try_switch_in_place(&mut self, engine: CpuEngine) -> anyhow::Result<bool>;
}

/// Concrete backend enum dispatching to either the f32 (`Grid`/`Sparse`/`Direct`) or f64
/// (`F64`/`Yoshida4`) engine without dynamic dispatch overhead.
pub(super) enum CpuBackend {
    F32(Box<F32Sim>),
    F64(Box<F64Sim>),
}

impl CpuBackend {
    /// Single construction boundary routing `F64`/`Yoshida4` to [`F64Sim`] and `Grid`/`Sparse`/`Direct`
    /// to [`F32Sim`].
    pub(super) fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
        engine: CpuEngine,
    ) -> anyhow::Result<Self> {
        if engine.uses_f64() {
            Ok(Self::F64(Box::new(F64Sim::try_from_particles(
                config, particles, aux, seed, engine,
            )?)))
        } else {
            Ok(Self::F32(Box::new(F32Sim::try_from_particles(
                config, particles, aux, seed, engine,
            )?)))
        }
    }

    #[cfg(test)]
    pub(super) fn f32_sim(&self) -> &F32Sim {
        match self {
            Self::F32(sim) => sim,
            Self::F64(_) => panic!("expected f32 CPU backend"),
        }
    }

    #[cfg(test)]
    pub(super) fn f32_sim_mut(&mut self) -> &mut F32Sim {
        match self {
            Self::F32(sim) => sim,
            Self::F64(_) => panic!("expected f32 CPU backend"),
        }
    }
}

macro_rules! dispatch {
    ($self:expr, $method:ident $(, $arg:expr)*) => {
        match $self {
            Self::F32(sim) => CpuBackendOps::$method(&**sim $(, $arg)*),
            Self::F64(sim) => CpuBackendOps::$method(&**sim $(, $arg)*),
        }
    };
}

macro_rules! dispatch_mut {
    ($self:expr, $method:ident $(, $arg:expr)*) => {
        match $self {
            Self::F32(sim) => CpuBackendOps::$method(&mut **sim $(, $arg)*),
            Self::F64(sim) => CpuBackendOps::$method(&mut **sim $(, $arg)*),
        }
    };
}

impl CpuBackendOps for CpuBackend {
    fn engine(&self) -> CpuEngine {
        dispatch!(self, engine)
    }
    fn config(&self) -> &SimulationConfig {
        dispatch!(self, config)
    }
    fn base_config(&self) -> &SimulationConfig {
        dispatch!(self, base_config)
    }
    fn set_base_config(&mut self, config: SimulationConfig) {
        dispatch_mut!(self, set_base_config, config)
    }
    fn particle_count(&self) -> u32 {
        dispatch!(self, particle_count)
    }
    fn step_count(&self) -> u64 {
        dispatch!(self, step_count)
    }
    fn sim_time(&self) -> f64 {
        dispatch!(self, sim_time)
    }
    fn set_clock(&mut self, step: u64, sim_time: f64) {
        dispatch_mut!(self, set_clock, step, sim_time)
    }
    fn set_brush(&mut self, brush: BrushState) {
        dispatch_mut!(self, set_brush, brush)
    }
    fn advance_empty_step(&mut self) {
        dispatch_mut!(self, advance_empty_step)
    }
    fn step_one(&mut self) {
        dispatch_mut!(self, step_one)
    }
    fn post_step(&mut self) {
        dispatch_mut!(self, post_step)
    }
    fn finish_batch(&mut self) {
        dispatch_mut!(self, finish_batch)
    }
    fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        dispatch_mut!(self, update_overrides, overrides)
    }
    fn try_reload_config(&mut self, config: &SimulationConfig, seed: u64) -> anyhow::Result<()> {
        dispatch_mut!(self, try_reload_config, config, seed)
    }
    fn stats(&self) -> GpuStatsOut {
        dispatch!(self, stats)
    }
    fn snapshot(&self) -> ParticleSnapshot {
        dispatch!(self, snapshot)
    }
    fn pressure_tensor(&self) -> PressureTensor {
        dispatch!(self, pressure_tensor)
    }
    fn engine_state(&self) -> EngineState {
        dispatch!(self, engine_state)
    }
    fn display_state(&self) -> EngineState {
        dispatch!(self, display_state)
    }
    fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        dispatch_mut!(self, restore_engine_state, state)
    }
    fn evaluate_live_frame(&mut self, state: &EngineState) -> anyhow::Result<EngineState> {
        dispatch_mut!(self, evaluate_live_frame, state)
    }
    fn apply_live_state(
        &mut self,
        base: &SimulationConfig,
        overrides: &RuntimeOverrides,
        state: EngineState,
    ) {
        dispatch_mut!(self, apply_live_state, base, overrides, state)
    }
    fn neighbor_list_builds(&self) -> Option<u64> {
        dispatch!(self, neighbor_list_builds)
    }
    fn energy_exchange(&self) -> Option<EnergyExchange> {
        dispatch!(self, energy_exchange)
    }
    fn conserved_energy(&self) -> Option<f64> {
        dispatch!(self, conserved_energy)
    }
    fn barostat_counts(&self) -> BarostatCounts {
        dispatch!(self, barostat_counts)
    }
    fn minimization(&self) -> Option<Minimization> {
        dispatch!(self, minimization)
    }
    fn finish_device_events(&mut self) {
        dispatch_mut!(self, finish_device_events)
    }
    fn precision_state(&self) -> Option<&PrecisionState> {
        dispatch!(self, precision_state)
    }
    fn precision_totals(&self) -> Option<PrecisionTotals> {
        dispatch!(self, precision_totals)
    }
    fn switch_precision_engine(&mut self, engine: CpuEngine) -> anyhow::Result<()> {
        dispatch_mut!(self, switch_precision_engine, engine)
    }
    fn try_switch_in_place(&mut self, engine: CpuEngine) -> anyhow::Result<bool> {
        dispatch_mut!(self, try_switch_in_place, engine)
    }
}
