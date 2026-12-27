//! Starts a run from a saved frame instead of a generated configuration.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use hive_analytics::hydrate::align_frames_to_config;
use hive_analytics::{read_extended_xyz_frame, StartFrameProvenance};
use hive_core::dynamics::thermostatted_share;
use hive_core::{
    draw_thermal_velocities, ensure_valid_config, BoundaryMode, IntegratorMode, ParticleSnapshot,
    RuntimeOverrides, SimulationConfig, ThermostatMode,
};

use crate::cli::{FrameSelector, RunArgs};
use crate::study_bundle::sha256_file;

/// A saved frame that is ready to run.
pub(crate) struct StartFrame {
    pub snapshot: ParticleSnapshot,
    pub provenance: StartFrameProvenance,
    has_box: bool,
    has_velocities: bool,
}

/// The frame that a run continues from, if one was named.
pub(crate) fn start_frame(
    args: &RunArgs,
    cfg: &mut SimulationConfig,
    overrides: &RuntimeOverrides,
) -> Result<Option<StartFrame>> {
    let Some(path) = &args.start_from else {
        return Ok(None);
    };
    refuse_overwriting(path, args.out_xyz.as_deref())?;
    let frame = load_start_frame(path, args.start_frame, cfg, args.seed)?;
    refuse_ignored_overrides(overrides, &frame)?;
    println!(
        "Starting from frame {} (step {}) of {}",
        frame.provenance.frame,
        frame.provenance.step,
        path.display()
    );
    let s = &cfg.simulation;
    if s.integrator == IntegratorMode::VelocityVerlet && s.thermostat == ThermostatMode::NoseHoover
    {
        eprintln!(
            "Warning: a frame does not hold the state of the Nose-Hoover thermostat, which starts anew. To continue the same run, use --checkpoint and --resume."
        );
    }
    if let Some(warning) = drift_warning(&frame.snapshot, cfg) {
        eprintln!("Warning: {warning}");
    }
    Ok(Some(frame))
}

/// `velocityRescale` counts on a total momentum of zero. A frame can bring another one, which the
/// thermostat takes for heat, and the particles then stay colder than the target. Rescaling keeps
/// the share of the drift in the kinetic energy, so it is compared with the heat in the frame and
/// not with the target.
pub(super) fn drift_warning(snapshot: &ParticleSnapshot, cfg: &SimulationConfig) -> Option<String> {
    let s = &cfg.simulation;
    if thermostatted_share(cfg, snapshot.len()) >= 1.0 || s.remove_drift > 0 {
        return None;
    }
    // The engines ignore velocities along z in two dimensions.
    let dimensions = if s.three_dimensions { 3 } else { 2 };
    let mut momentum = [0.0f64; 3];
    let (mut mass, mut kinetic) = (0.0, 0.0);
    for (velocity, &kind) in snapshot.velocities.iter().zip(&snapshot.types) {
        let m = f64::from(cfg.particles.get(kind as usize)?.def.mass);
        for (p, &v) in momentum.iter_mut().zip(velocity).take(dimensions) {
            let v = f64::from(v);
            *p += m * v;
            kinetic += 0.5 * m * v * v;
        }
        mass += m;
    }
    let energy = 0.5 * momentum.iter().map(|p| p * p).sum::<f64>() / mass;
    // Thermal motion gives the centre of mass as much energy as every other particle.
    let thermal = (kinetic - energy) / snapshot.len().saturating_sub(1).max(1) as f64;
    (energy > 10.0 * thermal).then(|| {
        format!(
            "the start frame drifts as a whole, with a kinetic energy of {energy:.4}. `velocityRescale` counts it as heat, so that the particles stay colder than the target. Set `simulation.removeDrift` to remove the drift."
        )
    })
}

/// The frame decides about these settings, so an override would be recorded without any effect.
fn refuse_ignored_overrides(overrides: &RuntimeOverrides, frame: &StartFrame) -> Result<()> {
    let decided_by_frame = |path: &str| {
        path == "simulation.count"
            || (path.starts_with("particles.") && path.ends_with(".distribution"))
            || (frame.has_box && path.starts_with("simulation.size."))
            || (frame.has_velocities && path == "simulation.initTemperature")
    };
    let ignored = overrides.params.keys().find(|path| decided_by_frame(path));
    ensure!(
        ignored.is_none(),
        "--set {} has no effect together with --start-from, because the frame decides it",
        ignored.map_or("", String::as_str)
    );
    Ok(())
}

/// A new trajectory replaces its file, so it must not be written to the one it continues.
fn refuse_overwriting(start: &Path, output: Option<&Path>) -> Result<()> {
    let same = output.is_some_and(|output| {
        matches!(
            (start.canonicalize(), output.canonicalize()),
            (Ok(a), Ok(b)) if a == b
        )
    });
    ensure!(
        !same,
        "--out-xyz would overwrite {}, the file given to --start-from; choose another name",
        start.display()
    );
    Ok(())
}

/// Resolve a single frame without retaining the whole trajectory.
pub(super) fn selected_frame(
    path: &Path,
    selector: FrameSelector,
) -> Result<(usize, hive_analytics::ExtendedXyzFrame)> {
    let wanted = match selector {
        FrameSelector::Index(index) => Some(index),
        FrameSelector::Last => None,
    };
    let (count, frame) = read_extended_xyz_frame(path, wanted)?;
    Ok((selector.resolve(count)?, frame))
}

/// Reads one frame and adapts `cfg` to it. The particles, the box and the step come from the
/// frame. Interactions, masses and all run settings stay as configured.
pub(super) fn load_start_frame(
    path: &Path,
    selector: FrameSelector,
    cfg: &mut SimulationConfig,
    seed: u64,
) -> Result<StartFrame> {
    let (index, mut frame) = selected_frame(path, selector)
        .with_context(|| format!("reading the start frame from {}", path.display()))?;
    align_frames_to_config(std::slice::from_mut(&mut frame), cfg)?;
    ensure!(
        !frame.has_mixed_boundary,
        "the start frame is periodic in only some directions, which is not supported"
    );
    let (has_box, has_boundary) = (frame.has_box, frame.has_boundary);
    let mut snapshot = frame.snapshot;
    // These columns describe the saved configuration and would go stale with the first step.
    snapshot.cluster_ids = None;
    snapshot.local_counts.fill(0.0);
    let mut ids = HashSet::with_capacity(snapshot.len());
    ensure!(
        snapshot.orig_ids.iter().all(|id| ids.insert(*id)),
        "particle ids repeat in the start frame; remove its `id` column to number the particles anew"
    );

    if !has_boundary {
        snapshot.boundary = cfg.simulation.boundary;
    }
    adopt_geometry(&mut snapshot, has_box, cfg)?;
    ensure_valid_config(cfg)?;

    let has_velocities = frame.has_velocities;
    if !has_velocities {
        let s = &cfg.simulation;
        let dimensions = if s.three_dimensions { 3.0 } else { 2.0 };
        let temperature = s
            .init_temperature
            .unwrap_or(s.target_velocity / dimensions)
            .max(0.0);
        draw_thermal_velocities(&mut snapshot, temperature, seed);
        eprintln!(
            "The start frame has no velocities. Drew them from a Maxwell-Boltzmann distribution at T = {temperature}."
        );
    } else if snapshot.velocities.iter().all(|v| *v == [0.0; 3]) {
        eprintln!(
            "Warning: --start-from specifies zero velocities for every particle. Keeping them at rest. If these are placeholders, remove the velocity property and its columns to draw thermal velocities."
        );
    }
    let provenance = StartFrameProvenance {
        path: path.display().to_string(),
        sha256: sha256_file(path)?,
        frame: index,
        step: snapshot.step,
    };
    Ok(StartFrame {
        snapshot,
        provenance,
        has_box,
        has_velocities,
    })
}

/// Gives the frame and the configuration the same particle count, boundary and box.
fn adopt_geometry(
    snapshot: &mut ParticleSnapshot,
    has_box: bool,
    cfg: &mut SimulationConfig,
) -> Result<()> {
    let s = &mut cfg.simulation;
    ensure!(
        snapshot.is_3d == s.three_dimensions,
        "the start frame and the configuration differ in their number of dimensions"
    );
    let periodic = |mode: BoundaryMode| mode == BoundaryMode::Periodic;
    ensure!(
        periodic(snapshot.boundary) == periodic(s.boundary),
        "the start frame and the configuration disagree about periodic boundaries"
    );
    snapshot.boundary = s.boundary;
    s.count = u32::try_from(snapshot.len()).context("too many particles in the start frame")?;
    s.initial_cell = None;
    s.initial_lattice = false;
    s.initial_core_scale = None;
    if has_box {
        let [width, height, depth] = snapshot.box_size;
        s.size.width = width;
        s.size.height = height;
        if snapshot.is_3d {
            s.size.depth = depth;
        }
    } else {
        snapshot.box_size = s.size.as_array(s.three_dimensions);
        eprintln!("The start frame has no box. Kept the configured one.");
    }
    // Periodic coordinates are wrapped, but walls would push such particles in with huge forces.
    let axes = if snapshot.is_3d { 3 } else { 2 };
    let inside = |p: &[f32; 3]| {
        let mut edges = p.iter().zip(&snapshot.box_size).take(axes);
        edges.all(|(x, edge)| (-1e-3 * edge..=1.001 * edge).contains(x))
    };
    ensure!(
        periodic(s.boundary) || snapshot.positions.iter().all(inside),
        "particles of the start frame lie outside the walls; coordinates have to run from 0 to the length of the box"
    );
    Ok(())
}
