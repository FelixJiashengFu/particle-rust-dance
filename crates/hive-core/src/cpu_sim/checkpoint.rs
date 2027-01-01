#![forbid(unsafe_code)]

use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, ParticleGpu};
use crate::state::{dense_id_order, EngineState};

use super::spatial_grid::storage_key;
use super::CpuSimulation;

impl CpuSimulation {
    /// Apply only the discrete events due at a frame already advanced by the
    /// CUDA integrator. Never integrate or increment the clock a second time.
    pub fn finish_device_events(&mut self) {
        if self.has_reactions()
            && self
                .effective_config
                .should_run_reactions_at_step(self.step)
        {
            self.rebuild_grid();
            if self.apply_reactions() {
                self.rebuild_grid();
                self.compute_local_counts();
                self.last_virial = self.compute_all_forces();
            }
        }
        self.apply_barostat();
    }

    /// Transfer an in-progress run, including thermostat, minimizer and drift residuals.
    /// Re-evaluate forces with the destination search before its first half-kick.
    pub fn from_live_state(
        base: &crate::SimulationConfig,
        live: &crate::SimulationConfig,
        overrides: &crate::RuntimeOverrides,
        seed: u64,
        engine: super::CpuEngine,
        state: EngineState,
    ) -> anyhow::Result<Self> {
        overrides.validate_finite()?;
        state.ensure_layout(state.particles.len(), live.simulation.compensated_drift)?;
        let mut config = live.clone();
        config.simulation.size = state.box_size;
        let mut sim = Self::try_from_particles(&config, state.particles, state.aux, seed, engine)?;
        sim.base_config = base.clone();
        sim.overrides = overrides.clone();
        sim.step = state.step;
        sim.sim_time = state.sim_time;
        sim.nose_hoover_xi = state.nose_hoover_xi;
        sim.volume_moves.counts = state.volume_moves;
        sim.dynamics = state.dynamics;
        if let (Some(engine), Some(data)) = (&mut sim.precise, state.precise) {
            engine.state = data;
            engine.reconfigure(&sim.effective_config, &sim.pair_table);
            sim.initialize_precise();
        }
        Ok(sim)
    }

    /// The state between two steps, with all its bits.
    ///
    /// With a neighbor list the particles come in the order of their persistent numbers, because
    /// their order in memory depends on when the list was last built.
    pub fn engine_state(&self) -> EngineState {
        let mut state = self.display_state();
        state.precise = self.precision_state().cloned();
        state
    }

    /// A portable view for Studio. A cpu-f64 run keeps its working records
    /// on the CPU, without copying the full checkpoint for each refresh.
    pub fn display_state(&self) -> EngineState {
        let (particles, aux) = self.ordered_records();
        EngineState {
            precise: None,
            step: self.step,
            sim_time: self.sim_time,
            box_size: self.effective_config.simulation.size,
            nose_hoover_xi: self.nose_hoover_xi,
            stats: GpuStatsOut {
                sum_virial: self.last_virial,
                ..self.stats()
            },
            volume_moves: self.volume_moves.counts,
            dynamics: self.dynamics,
            particles,
            aux,
        }
    }

    /// Neighbor-list rebuilds may permute storage between otherwise identical runs.
    pub(super) fn record_order(&self) -> Vec<usize> {
        dense_id_order(&self.particles).unwrap_or_else(|| {
            let mut order: Vec<_> = (0..self.particles.len()).collect();
            order.sort_by_key(|&i| storage_key(&self.particles[i]));
            order
        })
    }

    fn ordered_records(&self) -> (Vec<ParticleGpu>, Vec<AuxParticleGpu>) {
        if self.neighbors.is_none() || self.precise.is_some() {
            return (self.particles.clone(), self.aux.clone());
        }
        let n = self.particles.len();
        let order = self.record_order();
        let particles = order.iter().map(|&i| self.particles[i]).collect();
        let mut aux: Vec<_> = order.iter().map(|&i| self.aux[i]).collect();
        let residuals = self.aux[n..].as_chunks::<2>().0;
        if !residuals.is_empty() {
            aux.extend(order.iter().flat_map(|&i| residuals[i]));
        }
        (particles, aux)
    }

    /// Continues from a state of a simulation with the same configuration, overrides and seed.
    /// Every later step then gives the same bits as in that simulation.
    ///
    /// An override of the `electrostatics` block after a volume move is an exception. It chooses the
    /// wave vectors of an Ewald sum for the box of that moment, which the state does not record. The
    /// continued run is then as accurate, but not the same in every bit.
    pub fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        state.ensure_layout(
            self.particles.len(),
            self.effective_config.simulation.compensated_drift,
        )?;
        anyhow::ensure!(
            self.precise.is_some() == state.precise.is_some(),
            "The checkpoint and the requested CPU precision differ"
        );
        if let Some(data) = &state.precise {
            anyhow::ensure!(
                state.box_size == self.effective_config.simulation.size,
                "The cpu-f64 checkpoint has a different box"
            );
            anyhow::ensure!(
                data.particles
                    .iter()
                    .all(|p| (p.kind as usize) < self.species_gpu.len()),
                "The cpu-f64 checkpoint has an unknown species"
            );
        }
        self.step = state.step;
        self.sim_time = state.sim_time;
        self.effective_config.simulation.size = state.box_size;
        self.nose_hoover_xi = state.nose_hoover_xi;
        self.last_virial = state.stats.sum_virial;
        self.volume_moves.counts = state.volume_moves;
        self.dynamics = state.dynamics;
        self.particles.clone_from(&state.particles);
        self.aux.clone_from(&state.aux);
        if let (Some(engine), Some(data)) = (&mut self.precise, &state.precise) {
            engine.state.clone_from(data);
            engine.reconfigure(&self.effective_config, &self.pair_table);
            engine.restore_search(self.species_gpu.len());
            engine.project(&mut self.particles, &mut self.aux);
            return Ok(());
        }
        // Without a neighbor list the particles are sorted by cell already, and this keeps their
        // order and their forces.
        self.rebuild_grid();
        Ok(())
    }

    /// Evaluate another frame of the same fixed-volume model, reusing the cell
    /// index and force scratch. No integration step is taken. Incoming forces
    /// are discarded so an external provider can be checked independently.
    pub fn evaluate_live_frame(&mut self, state: &EngineState) -> anyhow::Result<EngineState> {
        anyhow::ensure!(
            state.box_size == self.effective_config.simulation.size,
            "The frame has a different box"
        );
        self.restore_engine_state(state)?;
        if self.precise.is_some() {
            self.initialize_precise();
        } else if !self.particles.is_empty() {
            self.compute_local_counts();
            self.last_virial = self.compute_all_forces();
        }
        Ok(self.engine_state())
    }
}

#[cfg(test)]
mod tests;
