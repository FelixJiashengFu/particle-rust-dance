//! Single-precision CPU simulation backend (`Grid`, `Sparse`, `Direct`) implementing [`CpuBackendOps`].
#![forbid(unsafe_code)]

use crate::barostat::{updated_live_config, BarostatCounts};
use crate::config::{IntegratorMode, RuntimeOverrides, SimulationConfig};
use crate::dynamics::{DynamicsState, EnergyExchange};
use crate::fire::{self, FireState, Minimization};
use crate::gpu_types::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SpeciesGpu,
    SwTripletGpu,
};
use crate::init::try_init_particles;
use crate::state::{EngineState, ParticleSnapshot, PrecisionState};
use crate::stress::PressureTensor;
use crate::yaml_compat::{ensure_features_fit, OverrideUpdateError, ValidatedConfig};

use super::backend::CpuBackendOps;
use super::barostat::VolumeMoves;
use super::forces::{CpuPairCache, ExactScratch, FarField, ForceChunkScratch};
use super::neighbor_list::NeighborList;
use super::precision::PrecisionTotals;
use super::spatial_grid::SpatialGrid;
use super::{BrushState, CpuEngine};

/// Complete single-precision CPU simulation state for `Grid`, `Sparse`, and `Direct` engines.
pub(super) struct F32Sim {
    pub(super) base_config: SimulationConfig,
    pub(super) effective_config: SimulationConfig,
    pub(super) overrides: RuntimeOverrides,
    pub(super) brush: BrushState,
    pub(super) particles: Vec<ParticleGpu>,
    pub(super) aux: Vec<AuxParticleGpu>,
    pub(super) grid: SpatialGrid,
    pub(super) force_scratch: Vec<[f32; 4]>,
    pub(super) chunk_scratch: Vec<ForceChunkScratch>,
    /// Present while `simulation.neighborSkin` is positive.
    pub(super) neighbors: Option<NeighborList>,
    pub(super) exact_scratch: Vec<ExactScratch>,
    pub(super) species_gpu: Vec<SpeciesGpu>,
    pub(super) pair_table: Vec<PairInteractionGpu>,
    pub(super) pair_cache: CpuPairCache,
    /// Present with an `electrostatics` block.
    pub(super) far_field: Option<FarField>,
    pub(super) sw_triplets: Vec<SwTripletGpu>,
    pub(super) reactions_gpu: Vec<ReactionRuleGpu>,
    pub(super) reaction_claims: Vec<bool>,
    pub(super) step: u64,
    pub(super) sim_time: f64,
    pub(super) seed: u64,
    pub(super) nose_hoover_xi: f32,
    pub(super) last_virial: f32,
    pub(super) volume_moves: VolumeMoves,
    pub(super) dynamics: DynamicsState,
}

impl F32Sim {
    pub(super) fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        mut aux: Vec<AuxParticleGpu>,
        seed: u64,
        engine: CpuEngine,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            aux.len() == particles.len()
                || (config.simulation.compensated_drift && aux.len() == 3 * particles.len()),
            "invalid auxiliary particle layout"
        );
        ensure_features_fit(config)?;
        if config.simulation.compensated_drift {
            aux.resize(3 * particles.len(), AuxParticleGpu::default());
        }
        let mut pair_table = config.try_to_gpu_pair_table()?;
        let far_field = FarField::for_config(config, None, &mut pair_table)?;
        let sw_triplets = config.try_to_gpu_sw_triplets()?;
        let neighbors = NeighborList::for_config(config, &pair_table)?;
        let species_gpu = config.to_gpu_species();
        let mut sim = Self {
            base_config: config.clone(),
            effective_config: config.clone(),
            overrides: RuntimeOverrides::default(),
            brush: BrushState::default(),
            particles,
            aux,
            grid: SpatialGrid::for_engine(engine),
            force_scratch: Vec::new(),
            chunk_scratch: Vec::new(),
            neighbors,
            exact_scratch: Vec::new(),
            species_gpu,
            pair_cache: CpuPairCache::from_pair_table(&pair_table, config.particles.len()),
            pair_table,
            far_field,
            sw_triplets,
            reactions_gpu: config.to_gpu_reactions(),
            reaction_claims: Vec::new(),
            step: 0,
            sim_time: 0.0,
            seed,
            nose_hoover_xi: 0.0,
            last_virial: 0.0,
            volume_moves: VolumeMoves::default(),
            dynamics: DynamicsState::default(),
        };
        sim.initialize_forces();
        Ok(sim)
    }

    /// Rebuilds the grid and cached forces before integrating from the current positions.
    pub(super) fn initialize_forces(&mut self) {
        self.rebuild_grid();
        if self.particles.is_empty() {
            self.force_scratch.clear();
            self.chunk_scratch.clear();
            return;
        }
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();
    }

    pub(super) fn effective_target_thermostat(&self) -> (f32, f32) {
        self.effective_config
            .resolve_thermostat_targets(self.step, &self.overrides)
    }
}

impl CpuBackendOps for F32Sim {
    fn engine(&self) -> CpuEngine {
        self.grid.engine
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
        self.single_step();
    }

    fn post_step(&mut self) {
        self.apply_barostat();
    }

    fn finish_batch(&mut self) {}

    fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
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
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let mut pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let same_box = effective.simulation.size == self.effective_config.simulation.size;
        let plan = self.far_field.as_ref().and_then(FarField::plan).cloned();
        let far_field =
            FarField::for_config(&effective, plan.filter(|_| same_box), &mut pair_table)
                .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let sw_triplets = effective
            .try_to_gpu_sw_triplets()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        if refresh_forces {
            self.neighbors = NeighborList::for_config(&effective, &pair_table)
                .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        }
        if fire::restarts(&self.effective_config, &effective) {
            self.dynamics.fire = FireState::default();
            if self.effective_config.simulation.integrator == IntegratorMode::Fire {
                self.stop_all_particles();
            }
        }
        self.overrides = overrides.clone();
        self.species_gpu = self.effective_config.pack_override_species(&effective);
        self.effective_config = effective;
        self.pair_table = pair_table;
        self.far_field = far_field;
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = sw_triplets;
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        let changed = |sp: &SpeciesGpu| sp.convert_meta[2] != 0 || sp.convert_meta[3] != 0;
        if self.species_gpu.iter().any(changed) {
            for p in &mut self.particles {
                if let Some(sp) = self.species_gpu.get(p.type_id() as usize) {
                    if sp.convert_meta[2] != 0 {
                        p.pos_radius[3] = sp.phys[0];
                    }
                    if sp.convert_meta[3] != 0 {
                        p.vel_inv_mass[3] = sp.phys[2];
                    }
                }
            }
        }
        if refresh_forces {
            self.initialize_forces();
        }
        Ok(())
    }

    fn try_reload_config(&mut self, config: &SimulationConfig, seed: u64) -> anyhow::Result<()> {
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
        let mut pairs = effective.try_to_gpu_pair_table()?;
        let far_field = FarField::for_config(&effective, None, &mut pairs)?;
        let triplets = effective.try_to_gpu_sw_triplets()?;
        self.neighbors = NeighborList::for_config(&effective, &pairs)?;
        self.base_config = config.clone();
        self.effective_config = effective;
        self.overrides = overrides;
        self.seed = seed;
        self.particles = init.particles;
        self.aux = init.aux;
        if self.effective_config.simulation.compensated_drift {
            self.aux
                .resize(3 * self.particles.len(), AuxParticleGpu::default());
        }
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = pairs;
        self.far_field = far_field;
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = triplets;
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        self.step = 0;
        self.sim_time = 0.0;
        self.nose_hoover_xi = 0.0;
        self.last_virial = 0.0;
        self.volume_moves = VolumeMoves::default();
        self.dynamics = DynamicsState::default();
        if self.effective_config.requires_local_count()
            && !self.effective_config.has_stillinger_weber()
        {
            self.chunk_scratch.clear();
        } else {
            self.force_scratch.clear();
        }
        self.initialize_forces();
        Ok(())
    }

    fn stats(&self) -> GpuStatsOut {
        self.f32_stats()
    }

    fn snapshot(&self) -> ParticleSnapshot {
        self.f32_snapshot()
    }

    fn pressure_tensor(&self) -> PressureTensor {
        self.f32_pressure_tensor()
    }

    fn engine_state(&self) -> EngineState {
        self.f32_engine_state()
    }

    fn display_state(&self) -> EngineState {
        self.f32_display_state()
    }

    fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        self.f32_restore_engine_state(state)
    }

    fn evaluate_live_frame(&mut self, state: &EngineState) -> anyhow::Result<EngineState> {
        self.f32_evaluate_live_frame(state)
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
        self.nose_hoover_xi = state.nose_hoover_xi;
        self.volume_moves.counts = state.volume_moves;
        self.dynamics = state.dynamics;
    }

    fn neighbor_list_builds(&self) -> Option<u64> {
        self.neighbors.as_ref().map(NeighborList::builds)
    }

    fn energy_exchange(&self) -> Option<EnergyExchange> {
        self.f32_energy_exchange()
    }

    fn conserved_energy(&self) -> Option<f64> {
        self.f32_conserved_energy()
    }

    fn barostat_counts(&self) -> BarostatCounts {
        self.volume_moves.counts
    }

    fn minimization(&self) -> Option<Minimization> {
        self.f32_minimization()
    }

    fn finish_device_events(&mut self) {
        self.f32_finish_device_events();
    }

    fn precision_state(&self) -> Option<&PrecisionState> {
        None
    }

    fn precision_totals(&self) -> Option<PrecisionTotals> {
        None
    }

    fn switch_precision_engine(&mut self, _engine: CpuEngine) -> anyhow::Result<()> {
        anyhow::bail!("Both engines must use double precision")
    }

    fn try_switch_in_place(&mut self, _engine: CpuEngine) -> anyhow::Result<bool> {
        Ok(false)
    }
}
