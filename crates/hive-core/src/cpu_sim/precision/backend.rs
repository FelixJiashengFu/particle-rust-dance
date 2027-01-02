//! Double-precision CPU simulation backend (`F64` and `Yoshida4`) implementing [`CpuBackendOps`].
#![forbid(unsafe_code)]

use anyhow::{ensure, Result};

use super::{mass, Precision, PrecisionTotals};
use crate::barostat::{updated_live_config, BarostatCounts};
use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::cpu_sim::backend::CpuBackendOps;
use crate::cpu_sim::forces::FarField;
use crate::cpu_sim::neighbor_list::NeighborList;
use crate::cpu_sim::{BrushState, CpuEngine};
use crate::dynamics::{books_energy, DynamicsState, EnergyExchange};
use crate::fire::Minimization;
use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, SpeciesGpu};
use crate::init::try_init_particles;
use crate::state::{EngineState, ParticleSnapshot, PrecisionState};
use crate::stress::PressureTensor;
use crate::yaml_compat::{ensure_features_fit, OverrideUpdateError, ValidatedConfig};

/// Complete double-precision CPU simulation state for `CpuEngine::F64` and `CpuEngine::Yoshida4`.
pub(in crate::cpu_sim) struct F64Sim {
    pub(super) base_config: SimulationConfig,
    pub(super) effective_config: SimulationConfig,
    pub(super) overrides: RuntimeOverrides,
    pub(super) brush: BrushState,
    pub(super) particles: Vec<ParticleGpu>,
    pub(super) aux: Vec<AuxParticleGpu>,
    pub(super) species_gpu: Vec<SpeciesGpu>,
    pub(super) pair_table: Vec<PairInteractionGpu>,
    pub(super) far_field: Option<FarField>,
    pub(super) step: u64,
    pub(super) sim_time: f64,
    pub(super) seed: u64,
    pub(super) last_virial: f32,
    pub(super) dynamics: DynamicsState,
    pub(super) engine: CpuEngine,
    pub(super) has_neighbor_list: bool,
    pub(super) precision: Precision,
}

impl F64Sim {
    pub(in crate::cpu_sim) fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        mut aux: Vec<AuxParticleGpu>,
        seed: u64,
        engine: CpuEngine,
    ) -> Result<Self> {
        ensure!(
            aux.len() == particles.len()
                || (config.simulation.compensated_drift && aux.len() == 3 * particles.len()),
            "invalid auxiliary particle layout"
        );
        ensure_features_fit(config)?;
        engine.validate_precision(config)?;
        if config.simulation.compensated_drift {
            aux.resize(3 * particles.len(), AuxParticleGpu::default());
        }
        let mut pair_table = config.try_to_gpu_pair_table()?;
        let far_field = FarField::for_config(config, None, &mut pair_table)?;
        let has_neighbor_list = NeighborList::for_config(config, &pair_table)?.is_some();
        let species_gpu = config.to_gpu_species();
        let precision = Precision::new(config, &pair_table, &particles, &aux, &species_gpu)?;
        let mut sim = Self {
            base_config: config.clone(),
            effective_config: config.clone(),
            overrides: RuntimeOverrides::default(),
            brush: BrushState::default(),
            particles,
            aux,
            species_gpu,
            pair_table,
            far_field,
            step: 0,
            sim_time: 0.0,
            seed,
            last_virial: 0.0,
            dynamics: DynamicsState::default(),
            engine,
            has_neighbor_list,
            precision,
        };
        sim.initialize_forces();
        Ok(sim)
    }

    pub(super) fn effective_target_thermostat(&self) -> (f32, f32) {
        self.effective_config
            .resolve_thermostat_targets(self.step, &self.overrides)
    }

    fn initialize_forces(&mut self) {
        self.precision.compute(
            &self.effective_config,
            &self.species_gpu,
            self.far_field.as_mut(),
        );
        self.last_virial = self.precision.state.virial as f32;
        self.precision.project(&mut self.particles, &mut self.aux);
    }
}

impl CpuBackendOps for F64Sim {
    fn engine(&self) -> CpuEngine {
        self.engine
    }

    fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    fn set_base_config(&mut self, config: SimulationConfig) {
        self.base_config = config;
    }

    fn particle_count(&self) -> u32 {
        self.particles.len() as u32
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn sim_time(&self) -> f64 {
        self.sim_time
    }

    fn set_clock(&mut self, step: u64, sim_time: f64) {
        self.step = step;
        self.sim_time = sim_time;
    }

    fn set_brush(&mut self, brush: BrushState) {
        self.brush = brush;
    }

    fn advance_empty_step(&mut self) {
        self.step = self.step.saturating_add(1);
        self.sim_time += self.effective_config.simulation.dt as f64;
    }

    fn step_one(&mut self) {
        self.precise_step();
    }

    fn post_step(&mut self) {}

    fn finish_batch(&mut self) {
        self.precision.project(&mut self.particles, &mut self.aux);
    }

    fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> std::result::Result<(), OverrideUpdateError> {
        if self.overrides == *overrides {
            return Ok(());
        }
        overrides.validate_finite()?;
        let requested = updated_live_config(
            &self.base_config,
            &self.overrides,
            overrides,
            self.effective_config.simulation.size,
        );
        let effective = ValidatedConfig::try_new(requested)
            .map_err(|err| {
                log::warn!(
                    "Rejected invalid RuntimeOverrides in CpuSimulation::update_overrides: {err}"
                );
                OverrideUpdateError::InvalidConfig(err)
            })?
            .into_inner();
        self.engine
            .validate_precision(&effective)
            .map_err(|err| OverrideUpdateError::InteractionTable(err.to_string()))?;
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let mut pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let same_box = effective.simulation.size == self.effective_config.simulation.size;
        let plan = self.far_field.as_ref().and_then(FarField::plan).cloned();
        let far_field =
            FarField::for_config(&effective, plan.filter(|_| same_box), &mut pair_table)
                .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        if refresh_forces {
            self.has_neighbor_list = NeighborList::for_config(&effective, &pair_table)
                .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?
                .is_some();
        }
        self.overrides = overrides.clone();
        self.species_gpu = self.effective_config.pack_override_species(&effective);
        self.effective_config = effective;
        self.pair_table = pair_table;
        self.far_field = far_field;
        let changed = |sp: &SpeciesGpu| sp.convert_meta[2] != 0 || sp.convert_meta[3] != 0;
        if self.species_gpu.iter().any(changed) {
            for (i, p) in self.particles.iter_mut().enumerate() {
                if let Some(sp) = self.species_gpu.get(p.type_id() as usize) {
                    if sp.convert_meta[2] != 0 {
                        p.pos_radius[3] = sp.phys[0];
                    }
                    if sp.convert_meta[3] != 0 {
                        p.vel_inv_mass[3] = sp.phys[2];
                        self.precision.state.particles[i].mass = mass(p, sp);
                    }
                }
            }
        }
        if refresh_forces {
            self.precision
                .reconfigure(&self.effective_config, &self.pair_table);
            self.initialize_forces();
        }
        Ok(())
    }

    fn try_reload_config(&mut self, config: &SimulationConfig, seed: u64) -> Result<()> {
        let mut overrides = self.overrides.clone();
        let effective = match ValidatedConfig::try_new(config.apply_overrides(&self.overrides)) {
            Ok(eff) => eff.into_inner(),
            Err(err) => {
                log::warn!(
                    "Clearing incompatible RuntimeOverrides in CpuSimulation::reload_config: {err}"
                );
                overrides.clear();
                ValidatedConfig::try_new(config.clone())?.into_inner()
            }
        };
        let init = try_init_particles(&effective, seed)?;
        let mut next =
            Self::try_from_particles(&effective, init.particles, init.aux, seed, self.engine)?;
        next.base_config = config.clone();
        next.overrides = overrides;
        next.brush = self.brush;
        *self = next;
        Ok(())
    }

    fn stats(&self) -> GpuStatsOut {
        self.precision.totals(&self.effective_config).portable()
    }

    fn snapshot(&self) -> ParticleSnapshot {
        let records = self.particles.iter().zip(&self.aux);
        ParticleSnapshot::from_records(
            records,
            &self.effective_config,
            &self.species_gpu,
            self.step,
            self.sim_time,
        )
    }

    fn pressure_tensor(&self) -> PressureTensor {
        self.precision
            .tensor(&self.effective_config, self.far_field.as_ref())
    }

    fn engine_state(&self) -> EngineState {
        let mut state = self.display_state();
        state.precise = Some(self.precision.state.clone());
        state
    }

    fn display_state(&self) -> EngineState {
        EngineState {
            precise: None,
            step: self.step,
            sim_time: self.sim_time,
            box_size: self.effective_config.simulation.size,
            nose_hoover_xi: 0.0,
            stats: GpuStatsOut {
                sum_virial: self.last_virial,
                ..self.stats()
            },
            volume_moves: BarostatCounts::default(),
            dynamics: self.dynamics,
            particles: self.particles.clone(),
            aux: self.aux.clone(),
        }
    }

    fn restore_engine_state(&mut self, state: &EngineState) -> Result<()> {
        state.ensure_layout(
            self.particles.len(),
            self.effective_config.simulation.compensated_drift,
        )?;
        let Some(data) = &state.precise else {
            anyhow::bail!("The checkpoint and the requested CPU precision differ");
        };
        ensure!(
            state.box_size == self.effective_config.simulation.size,
            "The cpu-f64 checkpoint has a different box"
        );
        ensure!(
            data.particles
                .iter()
                .all(|p| (p.kind as usize) < self.species_gpu.len()),
            "The cpu-f64 checkpoint has an unknown species"
        );
        self.step = state.step;
        self.sim_time = state.sim_time;
        self.effective_config.simulation.size = state.box_size;
        self.last_virial = state.stats.sum_virial;
        self.dynamics = state.dynamics;
        self.particles.clone_from(&state.particles);
        self.aux.clone_from(&state.aux);
        self.precision.state.clone_from(data);
        self.precision
            .reconfigure(&self.effective_config, &self.pair_table);
        self.precision.restore_search(self.species_gpu.len());
        self.precision.project(&mut self.particles, &mut self.aux);
        Ok(())
    }

    fn evaluate_live_frame(&mut self, state: &EngineState) -> Result<EngineState> {
        ensure!(
            state.box_size == self.effective_config.simulation.size,
            "The frame has a different box"
        );
        self.restore_engine_state(state)?;
        self.initialize_forces();
        Ok(self.engine_state())
    }

    fn apply_live_state(
        &mut self,
        base: &SimulationConfig,
        overrides: &RuntimeOverrides,
        state: EngineState,
    ) {
        self.base_config = base.clone();
        self.overrides = overrides.clone();
        self.step = state.step;
        self.sim_time = state.sim_time;
        self.dynamics = state.dynamics;
        if let Some(data) = state.precise {
            self.precision.state = data;
            self.precision
                .reconfigure(&self.effective_config, &self.pair_table);
            self.initialize_forces();
        }
    }

    fn neighbor_list_builds(&self) -> Option<u64> {
        self.has_neighbor_list.then(|| self.precision.builds())
    }

    fn energy_exchange(&self) -> Option<EnergyExchange> {
        books_energy(&self.effective_config).then_some(self.dynamics.exchange)
    }

    fn conserved_energy(&self) -> Option<f64> {
        let exchanged = self.energy_exchange()?.total();
        Some(self.precision.totals(&self.effective_config).total_energy - exchanged)
    }

    fn barostat_counts(&self) -> BarostatCounts {
        BarostatCounts::default()
    }

    fn minimization(&self) -> Option<Minimization> {
        None
    }

    fn finish_device_events(&mut self) {}

    fn precision_state(&self) -> Option<&PrecisionState> {
        Some(&self.precision.state)
    }

    fn precision_totals(&self) -> Option<PrecisionTotals> {
        Some(self.precision.totals(&self.effective_config))
    }

    fn switch_precision_engine(&mut self, engine: CpuEngine) -> Result<()> {
        ensure!(engine.uses_f64(), "Both engines must use double precision");
        engine.validate_precision(&self.effective_config)?;
        self.engine = engine;
        Ok(())
    }

    fn try_switch_in_place(&mut self, engine: CpuEngine) -> Result<bool> {
        if !engine.uses_f64() {
            return Ok(false);
        }
        self.switch_precision_engine(engine)?;
        Ok(true)
    }
}
