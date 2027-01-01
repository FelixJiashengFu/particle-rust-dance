//! Reads and restores the complete state of the engine.

use anyhow::Context;
use hive_core::{AuxParticleGpu, EngineState, GpuStatsOut, ParticleGpu};

use crate::types::ThermoStateGpu;

use super::GpuSimulation;

impl GpuSimulation {
    /// The state between two steps, with all its bits.
    pub fn engine_state(&self) -> anyhow::Result<EngineState> {
        let count = self.particle_count as usize;
        let (mut particles, mut aux) = (Vec::new(), Vec::new());
        if count > 0 {
            let bytes = |stride: usize| (count * stride) as u64;
            particles = self.read_buffer(
                &self.buffers.particles_a,
                bytes(std::mem::size_of::<ParticleGpu>()),
                "checkpoint_particles",
            )?;
            aux = self.read_buffer(&self.buffers.aux_a, self.aux_bytes(), "checkpoint_aux")?;
            if self.uses_list() {
                order_by_id(&mut particles, &mut aux);
            }
        }
        let thermostat: Vec<ThermoStateGpu> = self.read_buffer(
            &self.buffers.thermo_state,
            std::mem::size_of::<ThermoStateGpu>() as u64,
            "checkpoint_thermostat",
        )?;
        Ok(EngineState {
            precise: None,
            step: self.step_count,
            sim_time: self.sim_time,
            box_size: self.effective_config.simulation.size,
            nose_hoover_xi: thermostat
                .first()
                .map_or(0.0, |thermostat| thermostat.state[0]),
            stats: self.readback_stats()?,
            volume_moves: self.volume_moves.counts,
            dynamics: self.dynamics_state()?,
            particles,
            aux,
        })
    }

    /// Continues from a state of a simulation with the same configuration, overrides and seed.
    pub fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        anyhow::ensure!(
            state.precise.is_none(),
            "Resume a double-precision checkpoint with its original CPU backend"
        );
        self.write_engine_state(state, true)
    }

    /// Present the next frame of the *same* run from another solver. Keep readbacks,
    /// history, analysis jobs, selection and particle IDs alive across frame boundaries.
    pub fn present_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        self.health.ensure_sound()?;
        self.write_engine_state(state, false)?;
        // Analytics can update cluster membership after this solver took its copy.
        self.apply_uploaded_clusters();
        Ok(())
    }

    /// A direct pair search can have different tails than the GPU's cell stencil.
    /// Rebuild the GPU forces before using them for a half-kick.
    pub fn resume_gpu(&mut self) {
        self.pacer.restart();
        self.initialize_forces();
        self.invalidate_visual_cache(false);
    }

    fn write_engine_state(&mut self, state: &EngineState, restart: bool) -> anyhow::Result<()> {
        state.ensure_layout(
            self.particle_count as usize,
            self.effective_config.simulation.compensated_drift,
        )?;
        if restart || self.effective_config.simulation.size != state.box_size {
            self.set_live_box(state.box_size)
                .context("the saved box does not fit this GPU")?;
        }
        if restart {
            self.forget_previous_run();
            // Checkpoints made from imported frames can have sparse IDs.
            self.next_orig_id = state.particles.iter().fold(self.particle_count, |next, p| {
                next.max(p.orig_id().saturating_add(1))
            });
            self.invalidate_readback_rings();
            self.sim_epoch = self.sim_epoch.wrapping_add(1);
        }
        self.step_count = state.step;
        self.sim_time = state.sim_time;
        self.volume_moves.counts = state.volume_moves;
        self.restore_dynamics(&state.dynamics);

        let thermostat = ThermoStateGpu {
            state: [state.nose_hoover_xi, 1.0, 0.0, 0.0],
            ..Default::default()
        };
        let writes: [(&wgpu::Buffer, &[u8]); 4] = [
            (
                &self.buffers.particles_a,
                bytemuck::cast_slice(&state.particles),
            ),
            (&self.buffers.aux_a, bytemuck::cast_slice(&state.aux)),
            (&self.buffers.thermo_state, bytemuck::bytes_of(&thermostat)),
            (
                &self.buffers.stats_out,
                bytemuck::bytes_of::<GpuStatsOut>(&state.stats),
            ),
        ];
        for (buffer, bytes) in writes {
            self.queue.write_buffer(buffer, 0, bytes);
        }
        self.write_uniforms(&self.build_step_uniforms(self.step_count));

        // The saved forces and neighbor counts belong to the saved positions. The cell grid is
        // built anew in every step, and by the passes that need it between two steps.
        self.grid_dirty = true;
        self.mark_list_stale();
        self.forces_dirty = false;
        self.local_count_fresh = self.effective_config.requires_local_count();
        self.invalidate_visual_cache(restart);
        Ok(())
    }
}

/// Sorts the records of a state by persistent number. With a neighbor list the order in memory
/// depends on when the list was last built, and a saved state must not.
fn order_by_id(particles: &mut Vec<ParticleGpu>, aux: &mut Vec<AuxParticleGpu>) {
    let n = particles.len();
    let order = hive_core::state::dense_id_order(particles).unwrap_or_else(|| {
        let mut order: Vec<usize> = (0..n).collect();
        // Imported frames can repeat a number. The record itself then decides.
        order.sort_by_cached_key(|&i| {
            (
                particles[i].meta[1],
                bytemuck::cast::<_, [u32; 16]>(particles[i]),
            )
        });
        order
    });
    *particles = order.iter().map(|&i| particles[i]).collect();
    let residuals = aux[n..].as_chunks::<2>().0;
    *aux = order
        .iter()
        .map(|&i| aux[i])
        .chain(
            order
                .iter()
                .filter_map(|&i| residuals.get(i))
                .flatten()
                .copied(),
        )
        .collect();
}

#[cfg(test)]
mod tests;
