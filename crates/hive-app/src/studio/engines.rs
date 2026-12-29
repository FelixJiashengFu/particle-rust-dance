//! Active dynamics solver and the shared wgpu viewport. The display buffers always
//! contain the last committed frame, including when a worker fails partway through a batch.
use std::path::Path;

use crate::ui::i18n::{Msg, UiLang};
use anyhow::{Context, Result};
use hive_core::{
    BrushMode, BrushState, CpuEngine, CpuSimulation, OverrideUpdateError, RuntimeOverrides,
    SimulationConfig,
};
use hive_gpu::GpuSimulation;

mod external;
mod worker;

pub(crate) const DEMO: &str = include_str!("../../../../tools/examples/engine-switch.yml");
pub(crate) const DIRECT_LIMIT: u32 = 4096;
pub(crate) const EXTERNAL_LIMIT: u32 = 8192;

#[derive(Debug)]
pub(crate) struct Unsupported(pub Msg);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(UiLang::En.tr(self.0))
    }
}

impl std::error::Error for Unsupported {}

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, clap::ValueEnum)]
pub(crate) enum EngineChoice {
    #[default]
    #[value(alias = "gpu")]
    Native,
    Cpu,
    #[value(name = "cpu-sparse")]
    Sparse,
    #[value(name = "cpu-direct")]
    Direct,
    #[value(name = "openmm")]
    Openmm,
    Lammps,
}

impl EngineChoice {
    pub const ALL: [Self; 6] = [
        Self::Native,
        Self::Cpu,
        Self::Sparse,
        Self::Direct,
        Self::Openmm,
        Self::Lammps,
    ];

    pub fn external(self) -> bool {
        matches!(self, Self::Openmm | Self::Lammps)
    }

    fn cpu(self) -> Option<CpuEngine> {
        match self {
            Self::Cpu => Some(CpuEngine::Grid),
            Self::Sparse => Some(CpuEngine::Sparse),
            Self::Direct => Some(CpuEngine::Direct),
            _ => None,
        }
    }

    pub fn check(self, cfg: &SimulationConfig, count: u32) -> Result<(), Unsupported> {
        if self == Self::Direct && count > DIRECT_LIMIT {
            return Err(Unsupported(Msg::EngineDirectHint));
        }
        if self.external() {
            if !(1..=EXTERNAL_LIMIT).contains(&count) {
                return Err(Unsupported(Msg::EngineCountLimit));
            }
            external::parameters(cfg)?;
        }
        Ok(())
    }
}

enum Solver {
    Gpu,
    Cpu(EngineChoice, Option<Box<CpuSimulation>>),
    External(Box<external::External>),
}

pub(crate) struct Live {
    pub gpu: GpuSimulation,
    solver: Solver,
    pending: Option<Box<external::Connection>>,
    brush: BrushState,
    pub failure: Option<String>,
}

fn transfer(
    gpu: &GpuSimulation,
    choice: EngineChoice,
    brush: BrushState,
) -> Result<Box<CpuSimulation>> {
    let mut cpu = CpuSimulation::from_live_state(
        gpu.base_config(),
        gpu.config(),
        gpu.overrides(),
        gpu.seed(),
        choice.cpu().context("Expected a CPU engine")?,
        gpu.engine_state()?,
    )?;
    cpu.set_brush(brush);
    Ok(Box::new(cpu))
}

impl Live {
    pub fn new(gpu: GpuSimulation) -> Self {
        Self {
            gpu,
            solver: Solver::Gpu,
            pending: None,
            brush: BrushState::default(),
            failure: None,
        }
    }

    pub fn current(&self) -> EngineChoice {
        match &self.solver {
            Solver::Gpu => EngineChoice::Native,
            Solver::Cpu(kind, _) => *kind,
            Solver::External(ext) => ext.choice,
        }
    }

    pub fn provider(&self) -> &str {
        match &self.solver {
            Solver::Gpu => self.gpu.adapter_name(),
            Solver::Cpu(_, _) => "Particle/Dance · Rayon",
            Solver::External(ext) => &ext.provider,
        }
    }

    pub fn cancel_connection(&mut self) {
        self.pending = None;
    }

    /// Keep rendering the current solver while a Python package imports and prepares
    /// its first frame. A cancelled or failed worker never becomes the active engine.
    pub fn select_interactive(
        &mut self,
        choice: EngineChoice,
        python: Option<&Path>,
    ) -> Result<bool> {
        if !choice.external() || choice == self.current() {
            self.select(choice, python)?;
            return Ok(true);
        }
        if let Some(mut pending) = self.pending.take().filter(|p| p.engine.choice == choice) {
            if pending.ready(&self.gpu, false)? {
                self.solver = Solver::External(pending.engine);
                self.failure = None;
                return Ok(true);
            }
            self.pending = Some(pending);
        } else {
            let path = python
                .context("Select a Python interpreter with the requested engine installed.")?;
            self.pending = Some(Box::new(external::Connection::start(
                &self.gpu, choice, path,
            )?));
        }
        Ok(false)
    }

    /// Only commit after the destination accepts the actual frame, including any
    /// spawned particles. On error the old solver is still attached and runnable.
    pub fn select(&mut self, choice: EngineChoice, python: Option<&Path>) -> Result<()> {
        self.cancel_connection();
        if self.current() == choice {
            return Ok(());
        }
        let gpu = &mut self.gpu;
        choice.check(gpu.config(), gpu.particle_count())?;
        let next = match choice {
            EngineChoice::Native => {
                gpu.resume_gpu();
                Solver::Gpu
            }
            EngineChoice::Openmm | EngineChoice::Lammps => {
                let path = python
                    .context("Select a Python interpreter with the requested engine installed.")?;
                let mut opening = external::Connection::start(gpu, choice, path)?;
                opening.ready(gpu, true)?;
                Solver::External(opening.engine)
            }
            _ => {
                let cpu = transfer(gpu, choice, self.brush)?;
                gpu.present_engine_state(&cpu.engine_state())?;
                Solver::Cpu(choice, Some(cpu))
            }
        };
        self.solver = next;
        self.failure = None;
        Ok(())
    }

    pub fn step(&mut self, passes: u32) -> Result<()> {
        if passes == 0 {
            return Ok(());
        }
        let gpu = &mut self.gpu;
        match &mut self.solver {
            Solver::Gpu => gpu.step(passes),
            Solver::Cpu(choice, cached) => {
                let cpu = match cached {
                    Some(cpu) => cpu,
                    None => cached.insert(transfer(gpu, *choice, self.brush)?),
                };
                cpu.step(passes);
                gpu.present_engine_state(&cpu.engine_state())?;
            }
            Solver::External(ext) => ext.advance(gpu, passes)?,
        }
        Ok(())
    }

    fn recover(&mut self, err: &anyhow::Error) {
        self.failure = Some(format!("{} · {err:#}", self.provider()));
        self.solver = Solver::Gpu;
        self.gpu.resume_gpu();
    }

    pub fn interactive_external(&mut self, passes: u32) -> u32 {
        let Solver::External(ext) = &mut self.solver else {
            return 0;
        };
        if passes == 0 {
            return 0;
        }
        match ext.interactive(&mut self.gpu, passes) {
            Ok(completed) => completed,
            Err(err) => {
                self.recover(&err);
                0
            }
        }
    }

    pub fn step_or_pause(&mut self, passes: u32) -> Result<()> {
        if let Err(err) = self.step(passes) {
            self.recover(&err);
            return Err(err);
        }
        Ok(())
    }

    /// Editing, loading and scrubbing replace GPU records. Never let a cached solver
    /// write an old frame over them. A new external model requires explicit selection.
    pub fn frame_replaced(&mut self) {
        match &mut self.solver {
            Solver::Gpu => return,
            Solver::Cpu(choice, cache)
                if *choice != EngineChoice::Direct || self.gpu.particle_count() <= DIRECT_LIMIT =>
            {
                *cache = None;
                return;
            }
            _ => {}
        }
        self.solver = Solver::Gpu;
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        if self.gpu.overrides() == overrides {
            return Ok(());
        }
        let mut old = self.gpu.config().clone();
        self.gpu.update_overrides(overrides)?;
        // Frame pacing alone never changes the external model.
        old.simulation.passes_per_frame = self.gpu.config().simulation.passes_per_frame;
        if old != *self.gpu.config() || matches!(self.solver, Solver::Cpu(..)) {
            self.frame_replaced();
        }
        Ok(())
    }

    pub fn set_brush(&mut self, brush: BrushState) {
        self.brush = brush;
        self.gpu.set_brush(brush);
        match &mut self.solver {
            Solver::Cpu(_, Some(cpu)) => cpu.set_brush(brush),
            Solver::External(_) if brush.mode != BrushMode::Off => self.frame_replaced(),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests;
