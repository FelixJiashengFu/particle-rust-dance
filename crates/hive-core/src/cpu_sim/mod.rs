mod backend;
mod barostat;
mod brush;
mod checkpoint;
mod ensemble;
mod exact;
mod f32_backend;
mod forces;
mod integrator;
mod minimize;
mod neighbor_list;
mod observe;
mod ordered_sum;
mod parallel;
mod precision;
mod reactions;
mod recording;
mod shared_dynamics;
mod spatial_grid;

use glam::Vec3;

use crate::barostat::BarostatCounts;
use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::dynamics::EnergyExchange;
use crate::fire::Minimization;
use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, ParticleGpu};
use crate::init::try_init_particles;
use crate::state::{pack_snapshot_particles, EngineState, ParticleSnapshot, PrecisionState};
use crate::stress::PressureTensor;
use crate::yaml_compat::OverrideUpdateError;

use self::backend::{CpuBackend, CpuBackendOps};
use self::f32_backend::F32Sim;
use self::forces::FarField;

pub use self::brush::{BrushMode, BrushState};
pub use self::precision::PrecisionTotals;
pub use self::recording::StatsSample;
pub(crate) use self::spatial_grid::pos_to_cell_id;

/// Pair search and arithmetic used by a CPU run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuEngine {
    /// Dense cell tables, the historical CPU implementation.
    #[default]
    Grid,
    /// Sort the occupied cells and index only those cells.
    Sparse,
    /// Visit every pair, including distant pairs of potentials without a cutoff.
    Direct,
    /// Double-precision integration with a fixed-volume cell search, or
    /// all pairs for unbounded radial potentials.
    F64,
    /// Three symmetric Verlet substeps per outer step for smooth, periodic NVE runs.
    Yoshida4,
}

/// Rayon-parallel CPU molecular dynamics reference simulator.
pub struct CpuSimulation {
    backend: CpuBackend,
}

#[forbid(unsafe_code)]
impl CpuSimulation {
    pub fn new(config: &SimulationConfig, seed: u64) -> Self {
        Self::try_new(config, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Creates a `CpuSimulation` while enforcing particle/species limits and fallible allocations.
    pub fn try_new(config: &SimulationConfig, seed: u64) -> anyhow::Result<Self> {
        Self::try_new_with_engine(config, seed, CpuEngine::Grid)
    }

    /// Start on the selected engine, including the force evaluation at step zero.
    pub fn try_new_with_engine(
        config: &SimulationConfig,
        seed: u64,
        engine: CpuEngine,
    ) -> anyhow::Result<Self> {
        let init = try_init_particles(config, seed)?;
        Self::try_from_particles(config, init.particles, init.aux, seed, engine)
    }

    pub fn engine(&self) -> CpuEngine {
        self.backend.engine()
    }

    /// Creates a `CpuSimulation` from explicit particle buffers (deterministic test setups).
    pub fn from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> Self {
        Self::try_from_particles(config, particles, aux, seed, CpuEngine::Grid)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Continues from `snapshot`: its particles, box, step and time, with forces evaluated anew.
    /// The random numbers are those that a run started with `seed` would use from this step on.
    pub fn from_snapshot(
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
        seed: u64,
    ) -> anyhow::Result<Self> {
        Self::from_snapshot_with_engine(config, snapshot, seed, CpuEngine::Grid)
    }

    /// As in [`Self::from_snapshot`], with explicit pair search.
    pub fn from_snapshot_with_engine(
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
        seed: u64,
        engine: CpuEngine,
    ) -> anyhow::Result<Self> {
        let (particles, aux, _) = pack_snapshot_particles(config, snapshot);
        let mut live = config.clone();
        if let Some(size) = snapshot.live_box(config) {
            live.simulation.size = size;
        }
        let mut sim = Self::try_from_particles(&live, particles, aux, seed, engine)?;
        sim.backend.set_base_config(config.clone());
        sim.backend.set_clock(snapshot.step, snapshot.sim_time);
        Ok(sim)
    }

    /// Transfer an in-progress run, including thermostat, minimizer and drift residuals.
    /// Re-evaluate forces with the destination search before its first half-kick.
    pub fn from_live_state(
        base: &SimulationConfig,
        live: &SimulationConfig,
        overrides: &RuntimeOverrides,
        seed: u64,
        engine: CpuEngine,
        state: EngineState,
    ) -> anyhow::Result<Self> {
        overrides.validate_finite()?;
        state.ensure_layout(state.particles.len(), live.simulation.compensated_drift)?;
        let mut config = live.clone();
        config.simulation.size = state.box_size;
        let particles = state.particles.clone();
        let aux = state.aux.clone();
        let mut sim = Self::try_from_particles(&config, particles, aux, seed, engine)?;
        sim.backend.apply_live_state(base, overrides, state);
        Ok(sim)
    }

    fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
        engine: CpuEngine,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            backend: CpuBackend::try_from_particles(config, particles, aux, seed, engine)?,
        })
    }

    /// The configuration in effect. Its box is the live one, also while a barostat moves it.
    pub fn config(&self) -> &SimulationConfig {
        self.backend.config()
    }

    pub fn base_config(&self) -> &SimulationConfig {
        self.backend.base_config()
    }

    pub fn particle_count(&self) -> u32 {
        self.backend.particle_count()
    }

    pub fn step_count(&self) -> u64 {
        self.backend.step_count()
    }

    pub fn sim_time(&self) -> f64 {
        self.backend.sim_time()
    }

    pub fn set_brush(&mut self, brush: BrushState) {
        self.backend.set_brush(brush);
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        self.backend.update_overrides(overrides)
    }

    pub fn reload_config(&mut self, config: &SimulationConfig, seed: u64) {
        if let Err(err) = self.try_reload_config(config, seed) {
            log::error!("Keeping the current CPU simulation after reload failed: {err:#}");
        }
    }

    /// Prepare the placement and interaction tables before changing the
    /// active run. An infeasible initial spacing leaves the old state intact.
    pub fn try_reload_config(
        &mut self,
        config: &SimulationConfig,
        seed: u64,
    ) -> anyhow::Result<()> {
        self.backend.try_reload_config(config, seed)
    }

    pub fn step(&mut self, passes: u32) {
        self.advance(passes, |_| {});
    }

    /// Advances `passes` steps and calls `sample` after each, before a volume move that is due.
    pub(super) fn advance(&mut self, passes: u32, sample: impl FnMut(&Self) + Send) {
        // Enter the pool once per batch. A sweep already runs inside its own pool.
        if passes > 1 && self.particle_count() >= 128 && rayon::current_thread_index().is_none() {
            rayon::scope(|_| self.advance_in_pool(passes, sample));
        } else {
            self.advance_in_pool(passes, sample);
        }
    }

    fn advance_in_pool(&mut self, passes: u32, mut sample: impl FnMut(&Self)) {
        for _ in 0..passes {
            if self.particle_count() == 0 {
                self.backend.advance_empty_step();
                sample(self);
            } else {
                self.backend.step_one();
                sample(self);
                self.backend.post_step();
            }
        }
        self.backend.finish_batch();
    }

    pub fn stats(&self) -> GpuStatsOut {
        self.backend.stats()
    }

    pub fn snapshot(&self) -> ParticleSnapshot {
        self.backend.snapshot()
    }

    /// Instantaneous pressure tensor `(Σ m·v⊗v + Σ r⊗f)/V`.
    ///
    /// Its trace gives the scalar pressure: pair and three-body forces count, walls and external
    /// fields do not. In 2D the `z` components are zero.
    pub fn pressure_tensor(&self) -> PressureTensor {
        self.backend.pressure_tensor()
    }

    /// Advances `passes` steps like [`Self::step`] and appends the pressure tensor after every
    /// step whose number is a multiple of `every`, before a volume move that is due there.
    pub fn step_recording_stress(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<PressureTensor>,
    ) {
        let every = u64::from(every.max(1));
        self.advance(passes, |sim| {
            if sim.step_count().is_multiple_of(every) {
                series.push(sim.pressure_tensor());
            }
        });
    }

    pub fn engine_state(&self) -> EngineState {
        self.backend.engine_state()
    }

    pub fn display_state(&self) -> EngineState {
        self.backend.display_state()
    }

    pub fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        self.backend.restore_engine_state(state)
    }

    pub fn evaluate_live_frame(&mut self, state: &EngineState) -> anyhow::Result<EngineState> {
        self.backend.evaluate_live_frame(state)
    }

    pub fn neighbor_list_builds(&self) -> Option<u64> {
        self.backend.neighbor_list_builds()
    }

    pub fn energy_exchange(&self) -> Option<EnergyExchange> {
        self.backend.energy_exchange()
    }

    pub fn conserved_energy(&self) -> Option<f64> {
        self.backend.conserved_energy()
    }

    pub fn barostat_counts(&self) -> BarostatCounts {
        self.backend.barostat_counts()
    }

    pub fn minimization(&self) -> Option<Minimization> {
        self.backend.minimization()
    }

    pub fn finish_device_events(&mut self) {
        self.backend.finish_device_events();
    }

    pub fn precision_state(&self) -> Option<&PrecisionState> {
        self.backend.precision_state()
    }

    pub fn precision_totals(&self) -> Option<PrecisionTotals> {
        self.backend.precision_totals()
    }

    /// Both double-precision engines use the same forces and checkpoint layout.
    /// Switch the integration schedule without round-tripping through a viewport.
    pub fn switch_precision_engine(&mut self, engine: CpuEngine) -> anyhow::Result<()> {
        self.backend.switch_precision_engine(engine)
    }

    /// Switches integration schedule in-place when both current and target engines share the same
    /// double-precision backend, returning `Ok(true)` if switched or `Ok(false)` if a full
    /// transfer is required.
    pub fn try_switch_in_place(&mut self, engine: CpuEngine) -> anyhow::Result<bool> {
        self.backend.try_switch_in_place(engine)
    }

    #[cfg(test)]
    fn f32_sim(&self) -> &F32Sim {
        self.backend.f32_sim()
    }

    #[cfg(test)]
    fn f32_sim_mut(&mut self) -> &mut F32Sim {
        self.backend.f32_sim_mut()
    }
}

#[forbid(unsafe_code)]
#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        Vec3::ZERO
    }
}

#[forbid(unsafe_code)]
#[inline]
fn clamp_vec3_finite(v: Vec3, max_len: f32) -> Vec3 {
    shared_dynamics::clamp_vec3_finite_real(v, max_len)
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
