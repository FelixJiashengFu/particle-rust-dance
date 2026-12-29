//! Canonical velocity rescaling, removal of drift and FIRE minimization on the GPU. The rules and
//! the random numbers are those of [`hive_core::dynamics`] and [`hive_core::fire`].

use hive_core::dynamics::{
    books_energy, degrees_of_freedom, removes_drift_at, RescaleDraw, SplitSum,
};
use hive_core::{
    DynamicsState, EnergyExchange, FireState, IntegratorMode, Minimization, SimulationConfig,
    ThermostatMode,
};

use crate::compute::stages::fire::FireStage;
use crate::compute::stages::rescale::RescaleStage;
use crate::types::{ExchangeStateGpu, FireStateGpu};

use super::GpuSimulation;

/// Steps before a run looks for the first time whether its search is over. It looks again when
/// the search has become longer by a quarter, so that the waiting costs little.
const FIRST_LOOK: u64 = 256;

/// Stages and states of these kinds of dynamics. Other runs build nothing.
#[derive(Default)]
pub(super) struct Dynamics {
    rescale: Option<RescaleStage>,
    fire: Option<FireStage>,
    /// Energy from accepted volume moves, which the CPU decides about.
    pub(super) volume_moves: f64,
    /// Steps of the present search, and how many of them were done at the last look.
    searched: u64,
    looked_at: u64,
    at_rest: bool,
}

pub(super) fn rescales(config: &SimulationConfig) -> bool {
    let s = &config.simulation;
    s.integrator == IntegratorMode::VelocityVerlet
        && s.thermostat == ThermostatMode::VelocityRescale
}

pub(super) fn searches(config: &SimulationConfig) -> bool {
    config.simulation.integrator == IntegratorMode::Fire
}

impl GpuSimulation {
    /// Builds what the present configuration needs and binds the present buffers.
    pub(super) fn prepare_dynamics(&mut self) {
        let config = &self.effective_config;
        if rescales(config) || config.simulation.remove_drift > 0 {
            self.prepare_rescaling();
        }
        if searches(&self.effective_config) {
            self.pipelines
                .force_variants
                .prepare_forces_only(&self.device);
            match &mut self.dynamics.fire {
                Some(stage) => stage.rebind(&self.device, &self.buffers),
                none => *none = Some(FireStage::new(&self.device, &self.buffers)),
            }
        }
    }

    /// Builds the stage that rescales velocities, removes drift and books the energy of both.
    fn prepare_rescaling(&mut self) {
        let (device, buffers) = (&self.device, &self.buffers);
        let momentum = self.list.as_ref().map(|list| list.momentum());
        match &mut self.dynamics.rescale {
            Some(stage) => stage.rebind(device, buffers, momentum),
            none => *none = Some(RescaleStage::new(device, buffers, momentum)),
        }
    }

    /// Random part of the velocity rescaling in step `step` at the target `target_v2`.
    pub(super) fn rescale_draw(&self, step: u64, target_v2: f32) -> [f32; 3] {
        let config = &self.effective_config;
        if !rescales(config) {
            return [0.0; 3];
        }
        let s = &config.simulation;
        let d = if s.three_dimensions { 3.0 } else { 2.0 };
        let draw = RescaleDraw::new(
            self.rng_seed(),
            step,
            degrees_of_freedom(config, self.particle_count as usize),
            f64::from((target_v2 / d).max(0.0)),
            f64::from(s.dt),
            f64::from(s.thermostat_tau),
        );
        [draw.loss, draw.gain, draw.cross].map(|x| x as f32)
    }

    pub(super) fn dispatch_velocity_rescaling(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_off: u32,
    ) {
        if let Some(stage) = &self.dynamics.rescale {
            stage.dispatch_rescaling(pass, dyn_off, self.particle_count);
        }
    }

    /// Needs the total momentum that the passes of the neighbor list have found.
    pub(super) fn dispatch_listed_drift_removal(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_off: u32,
    ) {
        if let Some(stage) = &self.dynamics.rescale {
            stage.dispatch_listed_drift_removal(pass, dyn_off, self.particle_count);
        }
    }

    /// Needs the sums that the passes of the neighbor list have found.
    pub(super) fn dispatch_listed_search_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        dyn_off: u32,
    ) {
        if let Some(stage) = &self.dynamics.fire {
            stage.dispatch_listed_step(pass, dyn_off, self.particle_count);
        }
    }

    pub(super) fn encode_drift_removal(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_off: u32,
        completed_step: u64,
    ) {
        let due = removes_drift_at(&self.effective_config, completed_step);
        if let Some(stage) = self.dynamics.rescale.as_ref().filter(|_| due) {
            stage.encode_drift_removal(encoder, dyn_off, self.particle_count);
        }
    }

    pub(super) fn encode_search_step(&self, encoder: &mut wgpu::CommandEncoder, dyn_off: u32) {
        if let Some(stage) = &self.dynamics.fire {
            stage.encode_step(encoder, dyn_off, self.particle_count);
        }
    }

    /// Whether the configuration is final, so that `passes` more steps need no work.
    pub(super) fn search_is_over(&mut self, passes: u32) -> anyhow::Result<bool> {
        if !searches(&self.effective_config) {
            return Ok(false);
        }
        let Dynamics {
            searched,
            looked_at,
            ..
        } = self.dynamics;
        if !self.dynamics.at_rest && searched >= (looked_at + looked_at / 4).max(FIRST_LOOK) {
            self.dynamics.looked_at = searched;
            self.dynamics.at_rest = self.fire_state()?.at_rest();
        }
        self.dynamics.searched = searched.saturating_add(u64::from(passes));
        Ok(self.dynamics.at_rest)
    }

    /// Starts a new search with the next step.
    pub(super) fn restart_search(&mut self) {
        self.dynamics.searched = 0;
        self.dynamics.looked_at = 0;
        self.dynamics.at_rest = false;
        if let Some(stage) = &self.dynamics.fire {
            let fresh = FireStateGpu::default();
            self.queue
                .write_buffer(&stage.state, 0, bytemuck::bytes_of(&fresh));
        }
    }

    /// Velocities of the search have no meaning outside of it.
    pub(super) fn stop_all_particles(&mut self) {
        self.prepare_dynamics();
        self.write_uniforms(&self.build_step_uniforms(self.step_count));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(stage) = &self.dynamics.fire {
            stage.encode_stop(&mut encoder, self.particle_count);
            // A settings change may stop the search without another force evaluation.
            // Clear sum_v2 and sum_ke together, preserving the potential and virial.
            let kinetic_bytes = std::mem::offset_of!(hive_core::GpuStatsOut, sum_pe) as u64;
            encoder.clear_buffer(&self.buffers.stats_out, 0, Some(kinetic_bytes));
        }
        self.submit_update(encoder);
    }

    /// Forgets everything about the previous run.
    pub(super) fn reset_dynamics(&mut self) {
        self.dynamics.volume_moves = 0.0;
        if let Some(stage) = &self.dynamics.rescale {
            let none = ExchangeStateGpu::default();
            self.queue
                .write_buffer(&stage.state, 0, bytemuck::bytes_of(&none));
        }
        self.restart_search();
    }

    fn exchange_state(&self) -> anyhow::Result<EnergyExchange> {
        let mut exchange = EnergyExchange {
            volume_moves: self.dynamics.volume_moves,
            ..Default::default()
        };
        if let Some(stage) = &self.dynamics.rescale {
            let bytes = std::mem::size_of::<ExchangeStateGpu>() as u64;
            let read: Vec<ExchangeStateGpu> =
                self.read_buffer(&stage.state, bytes, "exchange_state")?;
            let [heat, heat_rest, drift, drift_rest] = read[0].booked.map(f64::from);
            exchange.thermostat = SplitSum {
                high: heat,
                low: heat_rest,
            };
            exchange.drift_removal = SplitSum {
                high: drift,
                low: drift_rest,
            };
        }
        Ok(exchange)
    }

    fn fire_state(&self) -> anyhow::Result<FireState> {
        let Some(stage) = &self.dynamics.fire else {
            return Ok(FireState::default());
        };
        let bytes = std::mem::size_of::<FireStateGpu>() as u64;
        let read: Vec<FireStateGpu> = self.read_buffer(&stage.state, bytes, "fire_state")?;
        Ok(read[0].search)
    }

    pub(super) fn dynamics_state(&self) -> anyhow::Result<DynamicsState> {
        Ok(DynamicsState {
            exchange: self.exchange_state()?,
            fire: self.fire_state()?,
        })
    }

    /// Continues with `state`. The previous run must be forgotten before.
    pub(super) fn restore_dynamics(&mut self, state: &DynamicsState) {
        self.prepare_dynamics();
        self.dynamics.volume_moves = state.exchange.volume_moves;
        let (heat, drift) = (state.exchange.thermostat, state.exchange.drift_removal);
        if [heat, drift] != [SplitSum::default(); 2] {
            // An override may have switched the thermostat off, but its books stay open.
            self.prepare_rescaling();
        }
        if let Some(stage) = &self.dynamics.rescale {
            let saved = ExchangeStateGpu {
                booked: [heat.high, heat.low, drift.high, drift.low].map(|x| x as f32),
                ..Default::default()
            };
            self.queue
                .write_buffer(&stage.state, 0, bytemuck::bytes_of(&saved));
        }
        if let Some(stage) = &self.dynamics.fire {
            let saved = FireStateGpu {
                search: state.fire,
                ..Default::default()
            };
            self.queue
                .write_buffer(&stage.state, 0, bytemuck::bytes_of(&saved));
        }
        self.dynamics.at_rest = state.fire.at_rest();
    }

    /// Energy that thermostat, drift removal and volume moves have given to the particles since
    /// the start of the run; see [`hive_core::CpuSimulation::energy_exchange`]. Waits for the GPU.
    pub fn energy_exchange(&self) -> anyhow::Result<Option<EnergyExchange>> {
        books_energy(&self.effective_config)
            .then(|| self.exchange_state())
            .transpose()
    }

    /// The effective energy `H̃ = K + U − (exchanged energy)`; see
    /// [`hive_core::CpuSimulation::conserved_energy`]. Waits for the GPU.
    pub fn conserved_energy(&self) -> anyhow::Result<Option<f64>> {
        let Some(exchange) = self.energy_exchange()? else {
            return Ok(None);
        };
        let stats = self.readback_stats()?;
        let energy = f64::from(stats.sum_ke) + f64::from(stats.sum_pe);
        Ok(Some(energy - exchange.total()))
    }

    /// How far `integrator: fire` has come. `None` for other integrators. Reads a whole frame.
    pub fn minimization(&self) -> anyhow::Result<Option<Minimization>> {
        if !searches(&self.effective_config) {
            return Ok(None);
        }
        let state = self.fire_state()?;
        let frame = self.readback_snapshot()?;
        let tolerance = self.effective_config.simulation.force_tolerance;
        Ok(Some(Minimization::of_frame(&state, &frame, tolerance)))
    }
}
