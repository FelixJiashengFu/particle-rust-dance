//! Particle/Dance's own CUDA integrator. This has no Python, OpenMM or LAMMPS
//! dependency. A frame is published to the shared viewport only after the
//! entire batch and its device-to-host copies have completed successfully.
mod driver;
mod session;
mod setup;
pub(super) use session::Cache;
#[cfg(test)]
mod tests;

use anyhow::{ensure, Context, Result};
use driver::{CuDevicePtr, Device, Kernel, Scope};
use hive_core::barostat::Barostat;
use hive_core::{
    CpuEngine, CpuSimulation, EngineState, GpuStatsOut, IntegratorMode, SimUniformsGpu,
    SimulationConfig,
};
use hive_gpu::GpuSimulation;
use setup::{SystemBindings, Wave};

const CHUNK: usize = 1024;
const HEADER: usize = 5;
const REMOVE_DRIFT: u32 = 1 << 16;

pub(super) fn supported(cfg: &SimulationConfig, n: u32) -> bool {
    n > 0 && !cfg.particles.is_empty()
}

#[derive(Clone, Copy)]
struct Buffers {
    system: CuDevicePtr<SystemBindings>,
    frame: CuDevicePtr<[u32; 4]>,
    uniforms: CuDevicePtr<SimUniformsGpu>,
    cells: u32,
    waves: CuDevicePtr<Wave>,
    wave_count: u32,
}

#[derive(Clone, Copy)]
struct Plan {
    force: Kernel,
    team: u32,
    metal: bool,
    has_reactions: bool,
    barostat: Option<Barostat>,
}

pub(super) struct Simulation {
    device: Device,
    mem: Buffers,
    frame: EngineState,
    plan: Plan,
    batch: Vec<SimUniformsGpu>,
    staging: Vec<[u32; 4]>,
    static_uniform: Option<SimUniformsGpu>,
}

impl Buffers {
    fn finish_events(
        &self,
        ctx: &Scope<'_>,
        gpu: &GpuSimulation,
        frame: &mut EngineState,
        staging: &mut [[u32; 4]],
    ) -> Result<()> {
        let cfg = gpu.config();
        // Reuse the canonical, seeded host decisions at scheduled
        // reaction and barostat boundaries. No additional MD steps.
        let mut host = CpuSimulation::from_live_state(
            gpu.base_config(),
            cfg,
            gpu.overrides(),
            gpu.seed(),
            CpuEngine::Grid,
            frame.clone(),
        )?;
        host.finish_device_events();
        let previous = frame.box_size;
        *frame = host.engine_state();
        if self.wave_count > 0 && frame.box_size != previous {
            ctx.write(self.waves, &setup::waves(gpu, frame.box_size))?;
        }
        self.reset(ctx, frame, staging)
    }

    // Transfer one contiguous frame instead of paying four driver barriers.
    // Header holds grid status, totals, thermostat, exchange and drift.
    fn reset(&self, ctx: &Scope<'_>, state: &EngineState, host: &mut [[u32; 4]]) -> Result<()> {
        host[0] = [0; 4];
        host[1] = [0; 4];
        host[2] = [state.nose_hoover_xi.to_bits(), 1.0f32.to_bits(), 0, 0];
        let ex = state.dynamics.exchange;
        host[3] = [
            ex.thermostat.high,
            ex.thermostat.low,
            ex.drift_removal.high,
            ex.drift_removal.low,
        ]
        .map(|x| (x as f32).to_bits());
        host[4] = [0; 4];
        let (p, a) = host[HEADER..].split_at_mut(4 * state.particles.len());
        p.copy_from_slice(bytemuck::cast_slice(&state.particles));
        a.copy_from_slice(bytemuck::cast_slice(&state.aux));
        ctx.write(self.frame, host)
    }
    fn read(&self, ctx: &Scope<'_>, state: &mut EngineState, host: &mut [[u32; 4]]) -> Result<()> {
        ctx.read(self.frame, host)?;
        let counters = host[0];
        ensure!(
            counters[0] as usize == state.particles.len() && counters[1] == 0,
            "CUDA rejected invalid grid or non-finite values: {counters:?}"
        );
        let result = [host[1].map(f32::from_bits), host[2].map(f32::from_bits)];
        ensure!(
            result.iter().flatten().all(|x| x.is_finite()),
            "Non-finite CUDA statistics"
        );
        let book = host[3].map(f32::from_bits).map(f64::from);
        ensure!(
            book.iter().all(|v| v.is_finite()),
            "Non-finite exchange state"
        );
        let ex = &mut state.dynamics.exchange;
        [
            ex.thermostat.high,
            ex.thermostat.low,
            ex.drift_removal.high,
            ex.drift_removal.low,
        ] = book;
        let (p, a) = host[HEADER..].split_at(4 * state.particles.len());
        state.particles.copy_from_slice(bytemuck::cast_slice(p));
        state.aux.copy_from_slice(bytemuck::cast_slice(a));
        let [sum_v2, sum_ke, sum_pe, sum_virial] = result[0];
        state.stats = GpuStatsOut {
            sum_v2,
            sum_ke,
            sum_pe,
            sum_virial,
        };
        state.nose_hoover_xi = result[1][0];
        Ok(())
    }
}

impl Plan {
    fn step(
        &self,
        scope: &Scope<'_>,
        mem: Buffers,
        u: &SimUniformsGpu,
        slot: u32,
        initial: bool,
        last: bool,
    ) -> Result<()> {
        let n = u.counts[0];
        let cells = u.grid_cells[3];
        ensure!(
            n > 0 && cells > 0 && cells <= mem.cells,
            "CUDA grid outside reserved range"
        );
        let run = |kernel, num, block, opt| scope.launch(kernel, num, block, mem.system, slot, opt);
        run(Kernel::Clear, cells, 128, 0)?;
        run(Kernel::Drift, n, 128, u32::from(initial))?;
        run(Kernel::Pack, cells, 64, 0)?;
        let coord = u.flags[2] & 3;
        if coord != 0 {
            run(Kernel::Coord, n, 128, 0)?;
        }
        if coord == 2 {
            run(Kernel::Coord, n, 128, 1)?;
        }
        if self.metal {
            run(Kernel::Coord, n, 128, 2)?;
        }
        if u.flags[1] != 0 {
            run(Kernel::Angular, n, 64, 0)?;
        }
        if mem.wave_count > 0 {
            run(
                Kernel::Fourier,
                mem.wave_count
                    .checked_mul(128)
                    .context("Too many wave vectors")?,
                128,
                mem.wave_count,
            )?;
            run(
                Kernel::Field,
                n.checked_mul(128).context("Too many charged particles")?,
                128,
                mem.wave_count,
            )?;
        }
        run(
            self.force,
            n.checked_mul(self.team)
                .context("CUDA thread count overflow")?,
            128,
            u32::from(initial),
        )?;
        if !initial && u.flags[2] & REMOVE_DRIFT != 0 {
            run(Kernel::Totals, 256, 256, 2)?;
            run(Kernel::Bath, n, 128, 2)?;
        }
        if !initial && u.modes[0] == 0 && u.modes[1] != 0 {
            if u.modes[1] != 2 {
                run(Kernel::Totals, 256, 256, 1)?;
            }
            run(Kernel::Bath, n, 128, 0)?;
        }
        if last {
            run(Kernel::Totals, 256, 256, 0)?;
        }
        Ok(())
    }

    fn event_due(&self, cfg: &SimulationConfig, step: u64) -> bool {
        (self.has_reactions && cfg.should_run_reactions_at_step(step))
            || self.barostat.as_ref().is_some_and(|b| b.is_due(step))
    }

    // Only deterministic Verlet without a bath, brush, drift correction or
    // scheduled host event can reuse the same parameters for every step.
    fn reusable(&self, cfg: &SimulationConfig, u: &SimUniformsGpu) -> bool {
        u.modes[0] == 0
            && u.modes[1] == 0
            && u.flags[0] == 0
            && cfg.simulation.remove_drift == 0
            && self.barostat.is_none()
            && !self.has_reactions
    }

    fn repeat(
        &self,
        ctx: &mut Scope<'_>,
        mem: Buffers,
        u: &SimUniformsGpu,
        passes: u32,
    ) -> Result<()> {
        // A short batch seldom amortizes capture. For big grids the kernels
        // themselves dominate; keep direct launches for those workloads.
        let prefer_graph = passes >= 16 && u.counts[0] <= 1024;
        ctx.repeat(passes, prefer_graph, |scope| {
            self.step(scope, mem, u, 0, false, false)
        })?;
        ctx.launch(Kernel::Totals, 256, 256, mem.system, 0, 0)
    }
}

impl Simulation {
    pub(super) fn name(&self) -> &str {
        &self.device.name
    }

    pub(super) fn dispatch(&self) -> super::CudaDispatch {
        super::CudaDispatch {
            threads_per_particle: self.plan.team,
            graph_steps: self.device.graph_steps(),
        }
    }

    pub(super) fn advance(&mut self, gpu: &mut GpuSimulation, passes: u32) -> Result<()> {
        let cfg = gpu.config();
        let dt = f64::from(cfg.simulation.dt);
        let start = self.frame.step;
        let time = self.frame.sim_time;
        ensure!(
            start == gpu.step_count()
                && self.frame.particles.len() == gpu.particle_count() as usize,
            "Stale CUDA frame"
        );
        let end = start
            .checked_add(u64::from(passes))
            .context("CUDA step overflow")?;
        let mut ctx = self.device.enter()?;
        let plan = &self.plan;
        // A deterministic Verlet run with no thermostat or brush never reads
        // the per-step RNG key. Reuse its packed parameters on the device.
        let first = gpu.build_step_uniforms(start);
        if plan.reusable(cfg, &first) {
            let mut u = first;
            u.modes[2..].fill(0);
            if self
                .static_uniform
                .as_ref()
                .is_none_or(|v| bytemuck::bytes_of(v) != bytemuck::bytes_of(&u))
            {
                ctx.invalidate_graph();
                ctx.write(self.mem.uniforms, &[u])?;
                self.static_uniform = Some(u);
            }
            plan.repeat(&mut ctx, self.mem, &u, passes)?;
            self.mem.read(&ctx, &mut self.frame, &mut self.staging)?;
            self.frame.step = end;
            self.frame.sim_time = time + dt * f64::from(passes);
        } else {
            self.static_uniform = None;
            ctx.invalidate_graph();
        }
        while self.frame.step < end {
            self.batch.clear();
            let changed = if cfg.simulation.size != self.frame.box_size {
                let mut adjusted = cfg.clone();
                adjusted.simulation.size = self.frame.box_size;
                Some(adjusted.to_gpu_uniforms(0, 0))
            } else {
                None
            };
            let mut event = false;
            let fire = cfg.simulation.integrator == IntegratorMode::Fire;
            if fire && self.frame.dynamics.fire.at_rest() {
                self.frame.step = end;
                self.frame.sim_time = time + dt * f64::from(passes);
                break;
            }
            let limit =
                end.min(
                    self.frame
                        .step
                        .saturating_add(if fire { 1 } else { CHUNK as u64 }),
                );
            for step in self.frame.step..limit {
                let mut u = gpu.build_step_uniforms(step);
                if fire {
                    setup::fire_move(&mut self.frame, cfg, &mut u);
                }
                if hive_core::dynamics::removes_drift_at(cfg, step + 1) {
                    u.flags[2] |= REMOVE_DRIFT;
                }
                if let Some(c) = changed {
                    u.box_size = c.box_size;
                    u.grid_cells = c.grid_cells;
                }
                self.batch.push(u);
                event = plan.event_due(cfg, step + 1);
                if event {
                    break;
                }
            }
            ctx.write(self.mem.uniforms, &self.batch)?;
            let after = self.frame.step + self.batch.len() as u64;
            for (i, u) in self.batch.iter().enumerate() {
                let observe = (fire || event || after == end) && i + 1 == self.batch.len();
                plan.step(&ctx, self.mem, u, i as u32, false, observe)?;
            }
            self.frame.step = after;
            self.frame.sim_time = time + dt * ((after - start) as f64);
            if fire || event || after == end {
                self.mem.read(&ctx, &mut self.frame, &mut self.staging)?;
            }
            if event {
                self.mem
                    .finish_events(&ctx, gpu, &mut self.frame, &mut self.staging)?;
            }
        }
        drop(ctx);
        gpu.present_engine_state(&self.frame)?;
        Ok(())
    }
}
