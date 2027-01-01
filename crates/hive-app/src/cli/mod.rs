mod common;
mod gui;
mod render;
mod run;
mod sweep;
#[cfg(test)]
mod tests;
pub use self::common::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs, FrameSelector,
    MaterialsCliArgs, WindowFractionArgs,
};
pub use self::gui::GuiArgs;
pub use self::render::RenderArgs;
pub use self::run::{AnalyzeArgs, RestartArgs, RunArgs};
pub use self::sweep::{CompareArgs, CompareSortBy, SweepArgs};
use clap::{Args, Parser, Subcommand};
use std::ffi::OsString;
use std::path::PathBuf;

/// Filters out macOS LaunchServices process serial number arguments (`-psn_0_...`)
/// while preserving argv[0] and all user-supplied flags.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn strip_macos_psn_args<I, S>(args: I) -> Vec<OsString>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut iter = args.into_iter().map(Into::into);
    let mut out = Vec::new();
    if let Some(program) = iter.next() {
        out.push(program);
    }
    for arg in iter {
        if arg.to_str().is_some_and(|s| s.starts_with("-psn_")) {
            continue;
        }
        out.push(arg);
    }
    out
}

/// Returns process arguments ready for `Cli::parse_from`, stripping macOS `-psn_*` launch flags.
pub fn sanitized_os_args() -> Vec<OsString> {
    #[cfg(target_os = "macos")]
    {
        strip_macos_psn_args(std::env::args_os())
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::env::args_os().collect()
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "particle-dance",
    version,
    about = "Particle/Dance · GPU molecular dynamics, materials analysis & molecular workbench",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    #[command(flatten)]
    pub gui: GuiArgs,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Launch the interactive Scientific Studio GUI (default when no subcommand is given)
    Gui(GuiArgs),
    /// Run a headless simulation and optionally export XYZ, CSV, JSON, or PNG
    Run(Box<RunArgs>),
    /// Analyze a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`) and export observables
    Analyze(Box<AnalyzeArgs>),
    /// Run a deterministic multi-seed parameter sweep and export aggregated statistics
    Sweep(Box<SweepArgs>),
    /// Compare sweep conditions by matched seed with caveat auditing and multiple-testing adjustment
    PairedSweep(crate::paired_sweep::Args),
    /// Analyze HIVE trajectories (periodic CSV analyses or full analytics bundles)
    #[command(subcommand)]
    Trajectory(crate::trajectory::Analysis),
    /// Compare two ensembles of summary JSON runs and report observable deltas
    Compare(CompareArgs),
    /// Analyze electrolysis, hydrogen adsorption, battery life or charge transport
    #[command(subcommand)]
    Energy(crate::energy::Command),
    /// Measure bulk properties of a fluid: equation of state, viscosity and diffusion
    #[command(subcommand)]
    Fluid(crate::fluid::Command),
    /// Reconstruct a one-dimensional free-energy profile from harmonic umbrella windows (WHAM)
    Umbrella(crate::umbrella::Args),
    /// Explore two collective variables and compare equilibrium region populations
    Landscape(Box<crate::landscape::Args>),
    /// Evaluate the bundled local cyclohexane neural potential or run isolated NVE
    Deepmd(crate::deepmd::Args),
    /// Benchmark GPU or CPU simulation throughput across particle counts
    Bench(BenchArgs),
    /// Time one Studio engine on the shared periodic LJ example, including frame delivery
    EngineBench(crate::headless::engine_bench::Args),
    /// Run a simulation and render a high-resolution PNG via the offscreen 3D pipeline
    Render(RenderArgs),
    /// Parse and validate one or more YAML simulation configuration files
    Validate(ValidateArgs),
    /// Check engine forces and pressure against independent double-precision energy differences
    CheckForces(Box<CheckForcesArgs>),
    /// Compare matched seeds and export shell measurements, local deformation and S(k)
    Lab(Box<crate::lab::cli::Lab>),
    /// Generate molecular conformers and optional ZAO embeddings with local ZAO Workbench
    Zao(crate::zao::Args),
    /// Build an editable supercell with strain, vacancies or substitutions
    Crystal(crate::lab::cli::Crystal),
    /// List all built-in simulation presets
    Presets,
    /// List the 30 built-in themes (for `gui --theme` and `render --theme`)
    Themes,
}

#[derive(Debug, Clone, Args)]
pub struct CheckForcesArgs {
    #[command(flatten)]
    pub source: ConfigSourceArgs,
    /// Simulation backend whose results should be checked
    #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
    pub backend: BackendChoice,
    /// Deterministic seed for initialization and optional integration
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Start from a saved Extended XYZ frame and recompute the forces
    #[arg(long, value_name = "XYZ")]
    pub start_from: Option<PathBuf>,
    /// Zero-based frame number or last
    #[arg(long, default_value_t = FrameSelector::Last, value_parser = common::parse_frame_selector, requires = "start_from")]
    pub start_frame: FrameSelector,
    /// Steps to take before checking (use a few on a symmetric lattice)
    #[arg(long, default_value_t = 0)]
    pub steps: u32,
    /// Sample caps, energy and momentum at the start, every N steps and at the end
    #[arg(long, value_name = "N")]
    pub monitor_every: Option<std::num::NonZeroU32>,
    /// Fail after reporting if a monitored frame reaches 99.999% of a force or speed cap
    #[arg(long, requires = "monitor_every")]
    pub reject_caps: bool,
    /// Fail if any sampled |E - E_initial| / count exceeds this bound in simulation units
    #[arg(long, requires = "monitor_every", value_name = "LIMIT")]
    pub max_energy_change_per_particle: Option<f64>,
    /// Number of particles selected at evenly spaced ranks in original ID order
    #[arg(long, default_value_t = 8)]
    pub sample: usize,
    /// Check these original particle IDs instead of sampling
    #[arg(long, value_delimiter = ',', conflicts_with = "sample")]
    pub ids: Vec<u32>,
    /// Outer coordinate displacement in simulation length units
    #[arg(long, default_value_t = 1e-4)]
    pub displacement: f64,
    /// Absolute tolerance in the reported units
    #[arg(long, default_value_t = 1e-4)]
    pub atol: f64,
    /// Relative tolerance times the magnitude of the reference
    #[arg(long, default_value_t = 5e-4)]
    pub rtol: f64,
    /// Include all-pairs energy and strain checks above 1024 particles (at least quadratic)
    #[arg(long)]
    pub bulk: bool,
    /// Write the full comparison to a new JSON file
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    /// Return failure for mismatches or inconclusive derivatives after writing the report
    #[arg(long)]
    pub strict: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Particle counts. The double-precision CPU modes default to 512.
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = [1000_u32, 10000, 50000, 100000],
        default_value_if("backend", "cpu-f64", "512"),
        default_value_if("backend", "cpu-yoshida4", "512"),
        value_parser = clap::value_parser!(u32).range(1..=hive_core::MAX_PARTICLE_COUNT as i64)
    )]
    pub counts: Vec<u32>,

    /// Number of simulation steps per benchmark size
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
    pub steps: u64,

    /// Simulation backend to benchmark
    #[arg(long, value_enum, default_value_t = BackendChoice::Gpu)]
    pub backend: BackendChoice,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Built-in preset (32_nve_precision with a double CPU mode, otherwise 10_benchmark_100k)
    #[arg(long)]
    pub preset: Option<String>,

    /// Benchmark this YAML at its original particle count, box and initialization
    #[arg(long, value_name = "FILE", conflicts_with_all = ["counts", "preset"])]
    pub config: Option<PathBuf>,

    /// Warmup steps before measuring (default 5 on GPU, 2 on CPU)
    #[arg(long)]
    pub warmup: Option<u32>,

    /// Restart from the same warm state and verify the final state of every repeat
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub repeats: u32,

    /// Save all timings and final state digests to a new JSON file
    #[arg(long)]
    pub out_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct ValidateArgs {
    /// One or more YAML simulation files to parse and validate
    #[arg(value_name = "CONFIG_YML", required = true)]
    pub configs: Vec<PathBuf>,
}
