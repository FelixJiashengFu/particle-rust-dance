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

mod auto;
mod cuda;
mod external;
mod worker;

/// The actual native CUDA launch plan used for the last benchmark batch.
#[derive(serde::Serialize)]
pub(crate) struct CudaDispatch {
    threads_per_particle: u32,
    graph_steps: u32,
}

pub(crate) const DEMO: &str = include_str!("../../../../tools/examples/engine-switch.yml");
pub(crate) const DIRECT_LIMIT: u32 = 4096;
pub(crate) const EXTERNAL_LIMIT: u32 = 8192;
pub(crate) const AUTO_GRID: &str = "Rayon · CPU Auto → Grid";
pub(crate) const AUTO_SPARSE: &str = "Rayon · CPU Auto → Sparse";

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
    #[value(alias = "gpu", alias = "wgpu")]
    Native,
    Cuda,
    #[value(name = "cpu-auto")]
    Auto,
    Cpu,
    #[value(name = "cpu-sparse")]
    Sparse,
    #[value(name = "cpu-direct")]
    Direct,
    #[value(name = "cpu-f64")]
    Precision,
    #[value(name = "cpu-yoshida4")]
    Yoshida,
    #[value(name = "openmm")]
    Openmm,
    Lammps,
}

impl EngineChoice {
    pub const ALL: [Self; 10] = [
        Self::Native,
        Self::Cuda,
        Self::Auto,
        Self::Cpu,
        Self::Sparse,
        Self::Direct,
        Self::Precision,
        Self::Yoshida,
        Self::Openmm,
        Self::Lammps,
    ];

    pub fn external(self) -> bool {
        matches!(self, Self::Openmm | Self::Lammps)
    }

    pub(crate) fn uses_wsl(self) -> bool {
        cfg!(windows)
            && self == Self::Lammps
            && std::env::var_os("PARTICLE_DANCE_LAMMPS_WSL").is_some()
    }

    pub(crate) fn needs_python(self) -> bool {
        self.external() && !self.uses_wsl()
    }

    fn cpu(self) -> Option<CpuEngine> {
        match self {
            Self::Cpu => Some(CpuEngine::Grid),
            Self::Sparse => Some(CpuEngine::Sparse),
            Self::Direct => Some(CpuEngine::Direct),
            Self::Precision => Some(CpuEngine::F64),
            Self::Yoshida => Some(CpuEngine::Yoshida4),
            _ => None,
        }
    }

    pub fn check(self, cfg: &SimulationConfig, count: u32) -> Result<(), Unsupported> {
        if self == EngineChoice::Cuda && !cuda::supported(cfg, count) {
            return Err(Unsupported(Msg::EngineCudaLimit));
        }
        if let Some(engine) = self.cpu().filter(|e| e.uses_f64()) {
            CpuEngine::F64
                .validate_precision(cfg)
                .map_err(|_| Unsupported(Msg::EnginePrecisionLimit))?;
            engine
                .validate_precision(cfg)
                .map_err(|_| Unsupported(Msg::EngineYoshidaHint))?;
            if count > DIRECT_LIMIT && !cfg.pairwise.is_empty() {
                let table = cfg
                    .try_to_gpu_pair_table()
                    .map_err(|_| Unsupported(Msg::EnginePrecisionLimit))?;
                if hive_core::barostat::interaction_range(&table)
                    == hive_core::potentials::PairCutoff::Unbounded
                {
                    return Err(Unsupported(Msg::EnginePrecisionRange));
                }
            }
        }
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
    Cuda(Option<Box<cuda::Simulation>>),
    Cpu(EngineChoice, Option<Box<CpuSimulation>>),
    External(Box<external::External>),
}

pub(crate) struct Live {
    pub gpu: GpuSimulation,
    solver: Solver,
    cuda_cache: cuda::Cache,
    pending: Option<Box<external::Connection>>,
    brush: BrushState,
    pub failure: Option<String>,
}

fn transfer(
    gpu: &GpuSimulation,
    choice: EngineChoice,
    brush: BrushState,
) -> Result<Box<CpuSimulation>> {
    let state = gpu.engine_state()?;
    let engine = if choice == EngineChoice::Auto {
        auto::choose(gpu, &state)?
    } else {
        choice.cpu().context("Expected a CPU engine")?
    };
    let mut cpu = CpuSimulation::from_live_state(
        gpu.base_config(),
        gpu.config(),
        gpu.overrides(),
        gpu.seed(),
        engine,
        state,
    )?;
    cpu.set_brush(brush);
    Ok(Box::new(cpu))
}

impl Live {
    pub fn new(gpu: GpuSimulation) -> Self {
        Self {
            gpu,
            solver: Solver::Gpu,
            cuda_cache: cuda::Cache::default(),
            pending: None,
            brush: BrushState::default(),
            failure: None,
        }
    }

    pub fn current(&self) -> EngineChoice {
        match &self.solver {
            Solver::Gpu => EngineChoice::Native,
            Solver::Cuda(_) => EngineChoice::Cuda,
            Solver::Cpu(kind, _) => *kind,
            Solver::External(ext) => ext.choice,
        }
    }

    pub fn provider(&self) -> &str {
        match &self.solver {
            Solver::Gpu => self.gpu.adapter_name(),
            Solver::Cuda(Some(cuda)) => cuda.name(),
            Solver::Cuda(None) => "Particle/Dance CUDA",
            Solver::Cpu(EngineChoice::Auto, Some(cpu)) => match cpu.engine() {
                CpuEngine::Sparse => AUTO_SPARSE,
                _ => AUTO_GRID,
            },
            Solver::Cpu(EngineChoice::Precision, _) => "Particle/Dance · Rayon f64",
            Solver::Cpu(EngineChoice::Yoshida, _) => "Particle/Dance · Yoshida 4 (f64)",
            Solver::Cpu(_, _) => "Particle/Dance · Rayon",
            Solver::External(ext) => &ext.provider,
        }
    }

    pub(crate) fn cuda_dispatch(&self) -> Option<CudaDispatch> {
        match &self.solver {
            Solver::Cuda(Some(cuda)) => Some(cuda.dispatch()),
            _ => None,
        }
    }

    pub fn cancel_connection(&mut self) {
        self.pending = None;
        self.cuda_cache.cancel();
    }

    fn activate(&mut self, solver: Solver) {
        if let Solver::Cuda(Some(old)) = std::mem::replace(&mut self.solver, solver) {
            self.cuda_cache.park(*old);
        }
        self.failure = None;
    }

    /// Keep rendering the current solver while a Python package imports and prepares
    /// its first frame. A cancelled or failed worker never becomes the active engine.
    pub fn select_interactive(
        &mut self,
        choice: EngineChoice,
        python: Option<&Path>,
    ) -> Result<bool> {
        if choice == EngineChoice::Cuda && choice != self.current() {
            self.pending = None;
            choice.check(self.gpu.config(), self.gpu.particle_count())?;
            if !self.cuda_cache.prepare()? {
                return Ok(false);
            }
        } else {
            self.cuda_cache.cancel();
        }
        if !choice.external() || choice == self.current() {
            self.select(choice, python)?;
            return Ok(true);
        }
        if let Some(mut pending) = self.pending.take().filter(|p| p.engine.choice == choice) {
            if pending.ready(&self.gpu, false)? {
                self.activate(Solver::External(pending.engine));
                return Ok(true);
            }
            self.pending = Some(pending);
        } else {
            self.pending = Some(Box::new(external::Connection::start(
                &self.gpu, choice, python,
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
        if let (Some(engine), Solver::Cpu(active, Some(cpu))) = (choice.cpu(), &mut self.solver) {
            if engine.uses_f64() && cpu.engine().uses_f64() {
                cpu.switch_precision_engine(engine)?;
                *active = choice;
                return Ok(());
            }
        }
        let next = match choice {
            EngineChoice::Native => {
                gpu.resume_gpu();
                Solver::Gpu
            }
            EngineChoice::Cuda => {
                let cuda = cuda::Simulation::new(gpu, &mut self.cuda_cache)?;
                Solver::Cuda(Some(Box::new(cuda)))
            }
            EngineChoice::Openmm | EngineChoice::Lammps => {
                let mut opening = external::Connection::start(gpu, choice, python)?;
                opening.ready(gpu, true)?;
                Solver::External(opening.engine)
            }
            _ => {
                let cpu = transfer(gpu, choice, self.brush)?;
                gpu.present_engine_state(&cpu.display_state())?;
                Solver::Cpu(choice, Some(cpu))
            }
        };
        self.activate(next);
        Ok(())
    }

    pub fn step(&mut self, passes: u32) -> Result<()> {
        if passes == 0 {
            return Ok(());
        }
        let gpu = &mut self.gpu;
        match &mut self.solver {
            Solver::Gpu => gpu.step(passes),
            Solver::Cuda(cached) => {
                let cuda = match cached {
                    Some(cuda) => cuda,
                    None => {
                        cached.insert(Box::new(cuda::Simulation::new(gpu, &mut self.cuda_cache)?))
                    }
                };
                cuda.advance(gpu, passes)?;
            }
            Solver::Cpu(choice, cached) => {
                let cpu = match cached {
                    Some(cpu) => cpu,
                    None => cached.insert(transfer(gpu, *choice, self.brush)?),
                };
                cpu.step(passes);
                gpu.present_engine_state(&cpu.display_state())?;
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
            Solver::Cuda(cache)
                if cuda::supported(self.gpu.config(), self.gpu.particle_count()) =>
            {
                if let Some(old) = cache.take() {
                    self.cuda_cache.park(*old);
                }
                return;
            }
            Solver::Cpu(choice, cache)
                if choice
                    .check(self.gpu.config(), self.gpu.particle_count())
                    .is_ok() =>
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
        if let Solver::Cpu(choice @ (EngineChoice::Precision | EngineChoice::Yoshida), cache) =
            &mut self.solver
        {
            let old = self.gpu.overrides().clone();
            let next = hive_core::barostat::updated_live_config(
                self.gpu.base_config(),
                &old,
                overrides,
                self.gpu.config().simulation.size,
            );
            choice
                .check(&next, self.gpu.particle_count())
                .map_err(|err| OverrideUpdateError::InteractionTable(err.to_string()))?;
            self.gpu.update_overrides(overrides)?;
            if let Some(cpu) = cache {
                let refresh = cpu.config().force_parameters_differ(&next);
                if let Err(err) = cpu.update_overrides(overrides) {
                    self.gpu.update_overrides(&old)?;
                    return Err(err);
                }
                if refresh {
                    self.gpu
                        .present_engine_state(&cpu.display_state())
                        .map_err(|err| {
                            OverrideUpdateError::GpuLimitExceeded(format!(
                                "Failed to present CPU frame: {err:#}"
                            ))
                        })?;
                }
            }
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
