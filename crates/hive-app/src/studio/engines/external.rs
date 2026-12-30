//! Adapters for equivalent, finite-range periodic NVE models. Refuse unsupported
//! physics before launching anything.
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use hive_core::gpu_flags::{PAIR_LENNARD_JONES, PAIR_WCA};
use hive_core::{
    BarostatMode, BoundaryMode, CpuEngine, CpuSimulation, EngineState, IntegratorMode,
    SimulationConfig, ThermostatMode,
};
use hive_gpu::GpuSimulation;
use serde::Serialize;

use super::{
    worker::{Frame, Worker},
    EngineChoice, Msg, Unsupported,
};

pub(super) fn parameters(cfg: &SimulationConfig) -> Result<Vec<[f64; 3]>, Unsupported> {
    let s = &cfg.simulation;
    if s.boundary != BoundaryMode::Periodic
        || s.integrator != IntegratorMode::VelocityVerlet
        || s.thermostat != ThermostatMode::None
        || s.barostat != BarostatMode::None
        || s.remove_drift != 0
        || s.compensated_drift
        || s.magnetic_rotation
    {
        return Err(Unsupported(Msg::EngineNeedsNve));
    }
    if !cfg.individual.is_empty()
        || !cfg.three_body.is_empty()
        || !cfg.reactions.is_empty()
        || cfg.electrostatics.is_some()
        || !cfg.annealing.is_empty()
        || cfg.particles.iter().any(|p| p.def.convert_to.is_some())
    {
        return Err(Unsupported(Msg::EngineExtraTerms));
    }
    let half = 0.5 * f64::from(s.size.shortest_edge(s.three_dimensions));
    let pairs = cfg
        .try_to_gpu_pair_table()
        .map_err(|_| Unsupported(Msg::EngineIncompatible))?;
    pairs
        .iter()
        .map(|p| {
            let [sigma, eps, ws, we] = p.lj_wca.map(f64::from);
            let pair = match (p.meta[0], p.meta[3]) {
                (PAIR_LENNARD_JONES, 0) => [sigma, eps, f64::from(p.harm_gauss[2])],
                (PAIR_WCA, 0) => [ws, we, ws * 2.0_f64.powf(1.0 / 6.0)],
                _ => return Err(Unsupported(Msg::EnginePairRules)),
            };
            if pair.iter().any(|v| !v.is_finite() || *v <= 0.0)
                || pair[2] >= half
                || pair[2] > f64::from(s.min_grid_size)
            {
                return Err(Unsupported(Msg::EngineCutoff));
            }
            Ok(pair)
        })
        .collect()
}

#[derive(Serialize)]
struct Request {
    engine: &'static str,
    #[serde(rename = "box")]
    edges: [f64; 3],
    dt: f64,
    masses: Vec<f64>,
    pairs: Vec<[f64; 3]>,
    types: Vec<u32>,
    positions: Vec<[f64; 3]>,
    velocities: Vec<[f64; 3]>,
}

impl Request {
    fn new(cfg: &SimulationConfig, start: &EngineState, choice: EngineChoice) -> Result<Self> {
        let s = &cfg.simulation;
        let pairs = parameters(cfg)?;
        let mut edges = start.box_size.as_array(s.three_dimensions).map(f64::from);
        if !s.three_dimensions {
            edges[2] = edges[0].max(edges[1]);
        }
        let masses: Vec<_> = cfg
            .particles
            .iter()
            .map(|p| f64::from(p.def.mass))
            .collect();
        let mut positions = Vec::new();
        let mut velocities = Vec::new();
        let mut types = Vec::new();
        for p in &start.particles {
            let t = p.type_id();
            let mass = *masses.get(t as usize).context("Unknown species")?;
            ensure!(
                (mass * f64::from(p.vel_inv_mass[3]) - 1.0).abs() < 1e-5,
                "An imported particle has a different mass than its species."
            );
            let x = std::array::from_fn(|k| f64::from(p.pos_radius[k]));
            let v = std::array::from_fn(|k| f64::from(p.vel_inv_mass[k]));
            ensure!(
                s.three_dimensions || (x[2] == 0. && v[2] == 0.),
                "A 2D frame must lie in the z=0 plane."
            );
            ensure!(
                (0..3).all(|k| x[k] >= 0. && x[k] < edges[k] && v[k].is_finite()),
                "Use finite coordinates inside the periodic box."
            );
            types.push(t);
            positions.push(x);
            velocities.push(v);
        }
        let engine = match choice {
            EngineChoice::Openmm => "openmm",
            EngineChoice::Lammps => "lammps",
            _ => bail!("Expected an external engine"),
        };
        Ok(Self {
            engine,
            edges,
            dt: f64::from(s.dt),
            masses,
            pairs,
            types,
            positions,
            velocities,
        })
    }
}

/// The worker integrates every step. We keep the starting records for persistent IDs,
/// unwrapped origins and the conversion from relative to absolute step and time.
pub(super) struct External {
    worker: Worker,
    pub choice: EngineChoice,
    pub provider: String,
    start: EngineState,
    evaluator: Option<Box<CpuSimulation>>,
    indices: HashMap<u32, usize>,
    edges: [f64; 3],
    elapsed: u64,
    // At most one speculative step. Pausing never commits a frame and an
    // explicit single-step can consume this reply without stepping twice.
    pending_step: Option<Instant>,
}

/// A worker that has not yet accepted the initial frame. Dropping it cancels the
/// handover, without involving the current solver.
pub(super) struct Connection {
    pub engine: Box<External>,
    expected: &'static str,
    epoch: u64,
    config: SimulationConfig,
    started: std::time::Instant,
}

impl Connection {
    pub fn start(gpu: &GpuSimulation, choice: EngineChoice, path: Option<&Path>) -> Result<Self> {
        choice.check(gpu.config(), gpu.particle_count())?;
        ensure!(
            !choice.needs_python() || path.is_some(),
            "Select a Python interpreter with the requested engine installed."
        );
        let start = gpu.engine_state()?;
        let n = start.particles.len();
        ensure!(n > 0, "The current frame is empty.");
        let indices: HashMap<_, _> = start
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| (p.orig_id(), i))
            .collect();
        ensure!(
            indices.len() == n,
            "External engines require unique particle IDs."
        );
        let request = Request::new(gpu.config(), &start, choice)?;
        let worker = Worker::start(path, n, request.engine)?;
        worker.submit(serde_json::to_vec(&request)?)?;
        let engine = Box::new(External {
            worker,
            choice,
            provider: String::new(),
            start,
            evaluator: None,
            indices,
            edges: request.edges,
            elapsed: 0,
            pending_step: None,
        });
        Ok(Self {
            engine,
            expected: request.engine,
            epoch: gpu.sim_epoch(),
            config: gpu.config().clone(),
            started: std::time::Instant::now(),
        })
    }

    pub fn ready(&mut self, gpu: &GpuSimulation, wait: bool) -> Result<bool> {
        let ext = &mut self.engine;
        ensure!(
            self.epoch == gpu.sim_epoch()
                && ext.start.step == gpu.step_count()
                && ext.start.particles.len() == gpu.particle_count() as usize
                && self.config == *gpu.config(),
            "The simulation changed while the engine was loading"
        );
        let frame = if wait {
            ext.worker.receive()?
        } else if let Some(frame) = ext.worker.poll()? {
            frame
        } else {
            ensure!(
                self.started.elapsed() < std::time::Duration::from_secs(20),
                "Engine startup timed out"
            );
            return Ok(false);
        };
        ensure!(
            frame
                .provider
                .to_ascii_lowercase()
                .starts_with(self.expected),
            "Unexpected engine identifier"
        );
        ext.provider.clone_from(&frame.provider);
        ext.translate(gpu, frame, 0)?;
        Ok(true)
    }
}

impl External {
    fn request_one(&mut self) -> Result<()> {
        ensure!(self.pending_step.is_none(), "A step is already pending");
        self.worker.submit(vec![b'1'])?;
        self.pending_step = Some(Instant::now());
        Ok(())
    }

    /// Fast providers can still amortize a round trip over several steps.
    /// For a slow single step, yield to the event loop and keep the last committed
    /// display frame. The I/O thread timestamps completion independently of repaint.
    pub fn interactive(&mut self, gpu: &mut GpuSimulation, passes: u32) -> Result<u32> {
        const WAIT: Duration = Duration::from_millis(6);
        let (sent, reply) = if let Some(sent) = self.pending_step {
            (sent, self.worker.poll()?)
        } else if passes > 1 {
            self.advance(gpu, passes)?;
            return Ok(passes);
        } else {
            self.request_one()?;
            (
                self.pending_step.context("Missing step request")?,
                self.worker.receive_within(WAIT)?,
            )
        };
        let Some(frame) = reply else {
            ensure!(
                sent.elapsed() < Duration::from_secs(20),
                "Engine stopped responding"
            );
            return Ok(0);
        };
        self.pending_step = None;
        let slow = frame.received.saturating_duration_since(sent) > WAIT;
        self.commit(gpu, frame, 1)?;
        if slow {
            self.request_one()?;
        }
        Ok(1)
    }

    pub fn advance(&mut self, gpu: &mut GpuSimulation, passes: u32) -> Result<()> {
        let mut remaining = passes;
        if let Some(start) = self.pending_step.take() {
            let deadline = Duration::from_secs(20).saturating_sub(start.elapsed());
            let frame = self
                .worker
                .receive_within(deadline)?
                .context("Engine stopped responding")?;
            self.commit(gpu, frame, 1)?;
            remaining -= 1;
        }
        if remaining > 0 {
            let frame = self.worker.exchange(remaining.to_string().into_bytes())?;
            self.commit(gpu, frame, remaining)?;
        }
        Ok(())
    }

    fn commit(&mut self, gpu: &mut GpuSimulation, frame: Frame, passes: u32) -> Result<()> {
        let next = self
            .elapsed
            .checked_add(u64::from(passes))
            .context("Engine step overflow")?;
        let state = self.translate(gpu, frame, next)?;
        gpu.present_engine_state(&state)?;
        self.elapsed = next;
        Ok(())
    }

    fn translate(&mut self, gpu: &GpuSimulation, frame: Frame, step: u64) -> Result<EngineState> {
        let n = self.start.particles.len();
        ensure!(
            frame.provider == self.provider
                && frame.step == step
                && [
                    frame.positions.len(),
                    frame.forces.len(),
                    frame.velocities.len()
                ] == [n; 3]
                && frame.energy.is_finite(),
            "Inconsistent engine frame"
        );
        let mut state = self.start.clone();
        let cfg = gpu.config();
        let s = &cfg.simulation;
        state.step = self.start.step.checked_add(step).context("Step overflow")?;
        state.sim_time += step as f64 * f64::from(s.dt);
        for (i, (p, a)) in state.particles.iter_mut().zip(&mut state.aux).enumerate() {
            ensure!(
                glam::Vec3::from_array(frame.forces[i]).length() <= s.max_force
                    && glam::Vec3::from_array(frame.velocities[i]).length() <= s.max_velocity,
                "External trajectory exceeded the force or velocity limit"
            );
            for k in 0..3 {
                let x = frame.positions[i][k];
                if step == 0 {
                    ensure!(
                        x as f32 == p.pos_radius[k] && frame.velocities[i][k] == p.vel_inv_mass[k],
                        "The engine changed the starting frame"
                    );
                }
                let unwrapped =
                    (f64::from(a.unwrapped_local[k]) + (x - f64::from(p.pos_radius[k]))) as f32;
                ensure!(unwrapped.is_finite(), "Invalid external coordinate");
                let wrapped = x.rem_euclid(self.edges[k]) as f32;
                p.pos_radius[k] = if f64::from(wrapped) < self.edges[k] {
                    wrapped
                } else {
                    0.0
                };
                p.vel_inv_mass[k] = frame.velocities[i][k];
                a.unwrapped_local[k] = unwrapped;
            }
        }
        // Studio needs per-atom energy and the virial for display. Evaluate those once at
        // the returned positions without taking any local integration steps.
        let mut view = if let Some(evaluator) = &mut self.evaluator {
            evaluator.evaluate_live_frame(&state)?
        } else {
            let evaluator = CpuSimulation::from_live_state(
                gpu.base_config(),
                cfg,
                gpu.overrides(),
                gpu.seed(),
                CpuEngine::Grid,
                state,
            )?;
            self.evaluator.insert(Box::new(evaluator)).engine_state()
        };
        let tolerance = 0.002 + 2e-4 * frame.energy.abs() + n as f32 * 1e-5;
        ensure!(
            (view.stats.sum_pe - frame.energy).abs() <= tolerance,
            "Engine and Studio disagree on potential energy ({} vs {})",
            frame.energy,
            view.stats.sum_pe
        );
        for p in &mut view.particles {
            let force = frame.forces[self.indices[&p.orig_id()]];
            for (a, b) in p.force_pot[..3].iter_mut().zip(force) {
                ensure!(
                    (*a - b).abs() <= 0.01 + 0.001 * b.abs(),
                    "Engine and Studio disagree on forces"
                );
                *a = b;
            }
        }
        view.stats.sum_pe = frame.energy;
        Ok(view)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Live, Solver, DEMO};
    use super::*;

    #[test]
    fn an_in_flight_step_can_be_consumed_once_or_abandoned_on_switch() {
        let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
            return;
        };
        let cfg = hive_core::parse_yaml_config(DEMO).unwrap();
        let mut live = Live::new(GpuSimulation::new_headless(&cfg, 123).unwrap());
        for choice in [EngineChoice::Openmm, EngineChoice::Lammps] {
            live.select(choice, Some(Path::new(&path))).unwrap();
            let before = live.gpu.step_count();
            let Solver::External(engine) = &mut live.solver else {
                panic!()
            };
            engine.request_one().unwrap();
            assert!(engine.request_one().is_err());
            assert_eq!(live.interactive_external(0), 0);
            assert_eq!(live.gpu.step_count(), before);
            // A paused step must consume the pending reply, without submitting two.
            live.step(1).unwrap();
            assert_eq!(live.gpu.step_count(), before + 1);
            let until = Instant::now() + Duration::from_secs(15);
            let mut committed = 0;
            while committed < 5 {
                let steps = live.interactive_external(1);
                assert!(steps <= 1);
                committed += u64::from(steps);
                assert_eq!(live.gpu.step_count(), before + 1 + committed);
                assert!(live.failure.is_none(), "{:?}", live.failure);
                assert!(Instant::now() < until);
                std::thread::yield_now();
            }
            let Solver::External(engine) = &mut live.solver else {
                panic!()
            };
            if engine.pending_step.is_none() {
                engine.request_one().unwrap();
            }
            let frame = live.gpu.readback_snapshot().unwrap();
            live.select(EngineChoice::Native, None).unwrap();
            let switched = live.gpu.readback_snapshot().unwrap();
            assert_eq!(frame.step, switched.step);
            assert_eq!(frame.positions, switched.positions);
            assert_eq!(frame.velocities, switched.velocities);
            live.step(1).unwrap();
            assert_eq!(live.gpu.step_count(), before + 7);
        }
    }

    #[test]
    fn a_failed_worker_cannot_advance_or_replace_the_last_good_frame() {
        let Some(path) = std::env::var_os("HIVE_ENGINE_TEST_PYTHON") else {
            return;
        };
        let config = hive_core::parse_yaml_config(DEMO).unwrap();
        let mut live = Live::new(GpuSimulation::new_headless(&config, 3).unwrap());
        live.select(EngineChoice::Openmm, Some(Path::new(&path)))
            .unwrap();
        live.step(6).unwrap();
        let before = live.gpu.readback_snapshot().unwrap();
        let Solver::External(engine) = &live.solver else {
            panic!("expected live external engine")
        };
        // An invalid step count ends the real subprocess.
        assert!(engine.worker.exchange(b"0".to_vec()).is_err());
        assert!(live.step_or_pause(1).is_err());
        assert_eq!(live.current(), EngineChoice::Native);
        assert!(live.failure.as_deref().unwrap().contains("OpenMM"));
        let after = live.gpu.readback_snapshot().unwrap();
        assert_eq!(before.step, after.step);
        assert_eq!(before.sim_time, after.sim_time);
        assert_eq!(before.positions, after.positions);
        assert_eq!(before.velocities, after.velocities);
        live.step(2).unwrap();
        assert_eq!(live.gpu.step_count(), 8);
    }
}
