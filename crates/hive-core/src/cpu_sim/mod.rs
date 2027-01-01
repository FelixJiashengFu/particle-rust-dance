mod barostat;
mod brush;
mod checkpoint;
mod ensemble;
mod exact;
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
mod spatial_grid;

use glam::Vec3;

use crate::barostat::updated_live_config;
use crate::config::{IntegratorMode, RuntimeOverrides, SimulationConfig};
use crate::dynamics::DynamicsState;
use crate::fire::{self, FireState};
use crate::gpu_types::{
    AuxParticleGpu, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SpeciesGpu, SwTripletGpu,
};
use crate::init::try_init_particles;
use crate::state::{pack_snapshot_particles, ParticleSnapshot};
use crate::yaml_compat::{ensure_features_fit, OverrideUpdateError, ValidatedConfig};

use self::barostat::VolumeMoves;
use self::forces::{CpuPairCache, ExactScratch, FarField, ForceChunkScratch};
use self::neighbor_list::NeighborList;
use self::spatial_grid::SpatialGrid;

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
    base_config: SimulationConfig,
    effective_config: SimulationConfig,
    overrides: RuntimeOverrides,
    brush: BrushState,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    grid: SpatialGrid,
    precise: Option<Box<precision::Precision>>,
    force_scratch: Vec<[f32; 4]>,
    chunk_scratch: Vec<ForceChunkScratch>,
    /// Present while `simulation.neighborSkin` is positive.
    neighbors: Option<NeighborList>,
    exact_scratch: Vec<ExactScratch>,
    species_gpu: Vec<SpeciesGpu>,
    pair_table: Vec<PairInteractionGpu>,
    pair_cache: CpuPairCache,
    /// Present with an `electrostatics` block.
    far_field: Option<FarField>,
    sw_triplets: Vec<SwTripletGpu>,
    reactions_gpu: Vec<ReactionRuleGpu>,
    reaction_claims: Vec<bool>,
    step: u64,
    sim_time: f64,
    seed: u64,
    nose_hoover_xi: f32,
    last_virial: f32,
    volume_moves: VolumeMoves,
    dynamics: DynamicsState,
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
        self.grid.engine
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
        sim.base_config = config.clone();
        sim.step = snapshot.step;
        sim.sim_time = snapshot.sim_time;
        Ok(sim)
    }

    fn try_from_particles(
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
        let precise = if engine.uses_f64() {
            engine.validate_precision(config)?;
            Some(Box::new(precision::Precision::new(
                config,
                &pair_table,
                &particles,
                &aux,
                &species_gpu,
            )?))
        } else {
            None
        };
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
            precise,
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

    /// The configuration in effect. Its box is the live one, also while a barostat moves it.
    pub fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn particle_count(&self) -> u32 {
        self.particles.len() as u32
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn update_overrides(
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
        if self.precise.is_some() {
            self.engine()
                .validate_precision(&effective)
                .map_err(|err| OverrideUpdateError::InteractionTable(err.to_string()))?;
        }
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let mut pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        // A barostat may have moved the box since the wave vectors were chosen. They change only
        // together with the box or the settings that this override names.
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
            for (i, p) in self.particles.iter_mut().enumerate() {
                if let Some(sp) = self.species_gpu.get(p.type_id() as usize) {
                    if sp.convert_meta[2] != 0 {
                        p.pos_radius[3] = sp.phys[0];
                    }
                    if sp.convert_meta[3] != 0 {
                        p.vel_inv_mass[3] = sp.phys[2];
                        if let Some(engine) = &mut self.precise {
                            engine.state.particles[i].mass = precision::mass(p, sp);
                        }
                    }
                }
            }
        }
        if refresh_forces {
            if let Some(engine) = &mut self.precise {
                engine.reconfigure(&self.effective_config, &self.pair_table);
            }
            self.initialize_forces();
        }
        Ok(())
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
        if self.precise.is_some() {
            let mut next = Self::try_new_with_engine(&effective, seed, self.engine())?;
            next.base_config = config.clone();
            next.overrides = overrides;
            next.brush = self.brush;
            *self = next;
            return Ok(());
        }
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

    /// Rebuilds the grid and cached forces before integrating from the current positions.
    fn initialize_forces(&mut self) {
        if self.precise.is_some() {
            self.initialize_precise();
            return;
        }
        self.rebuild_grid();
        if self.particles.is_empty() {
            self.force_scratch.clear();
            self.chunk_scratch.clear();
            return;
        }
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();
    }

    pub fn step(&mut self, passes: u32) {
        self.advance(passes, |_| {});
    }

    /// Advances `passes` steps and calls `sample` after each, before a volume move that is due.
    fn advance(&mut self, passes: u32, sample: impl FnMut(&Self) + Send) {
        // Enter the pool once per batch. A sweep already runs inside its own pool.
        if passes > 1 && self.particles.len() >= 128 && rayon::current_thread_index().is_none() {
            rayon::scope(|_| self.advance_in_pool(passes, sample));
        } else {
            self.advance_in_pool(passes, sample);
        }
    }

    fn advance_in_pool(&mut self, passes: u32, mut sample: impl FnMut(&Self)) {
        for _ in 0..passes {
            if self.particles.is_empty() {
                self.step = self.step.saturating_add(1);
                self.sim_time += self.effective_config.simulation.dt as f64;
                sample(self);
            } else if self.precise.is_some() {
                self.precise_step();
                sample(self);
            } else {
                self.single_step();
                sample(self);
                self.apply_barostat();
            }
        }
        if let Some(engine) = &self.precise {
            engine.project(&mut self.particles, &mut self.aux);
        }
    }

    fn effective_target_thermostat(&self) -> (f32, f32) {
        self.effective_config
            .resolve_thermostat_targets(self.step, &self.overrides)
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
    if !v.is_finite() {
        return Vec3::ZERO;
    }
    let max_comp = v.x.abs().max(v.y.abs()).max(v.z.abs());
    // In three dimensions |v| <= sqrt(3) max(|v_i|). A factor of two
    // leaves room for rounding and skips normalization on ordinary steps.
    if max_comp == 0.0 || max_comp <= 0.5 * max_len {
        return v;
    }
    let scaled = v / max_comp;
    let s_len = scaled.length();
    let len = s_len * max_comp;
    if !len.is_finite() {
        return if s_len > 0.0 && s_len.is_finite() {
            (scaled / s_len) * max_len
        } else {
            Vec3::ZERO
        };
    }
    if len > max_len {
        (scaled / s_len) * max_len
    } else {
        v
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
