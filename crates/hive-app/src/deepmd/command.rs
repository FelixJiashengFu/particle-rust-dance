use super::dynamics::{chair, reconstruct_velocities, Frame, DT, MAX_STEPS};
use super::network::{Coordinates, Model};
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, validate_output_dir, write_manifest_json, DiagnosticsStatus,
    StudyArtifacts, StudyKind, StudyManifestV2, STUDY_SCHEMA_V2,
};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

const MAX_RUN_XYZ_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Number of 0.5 fs velocity-Verlet steps. Zero gives just the initial state
    #[arg(long, default_value_t = 0)]
    steps: usize,
    /// Initial internal temperature (50 to 450 K). No thermostat
    #[arg(long, default_value_t = 300.0, conflicts_with = "xyz")]
    temperature: f64,
    /// Single point only. One XYZ with six ring carbons then two H per carbon
    #[arg(long, value_name = "FILE", conflicts_with = "steps")]
    xyz: Option<PathBuf>,
    /// Create a new folder with Extended XYZ, CSV and model provenance
    #[arg(long, value_name = "NEW_DIR")]
    out: Option<PathBuf>,
}

fn parse_xyz_frame<'a>(lines: &mut impl Iterator<Item = &'a str>) -> Result<Coordinates> {
    let header = lines.next().context("Missing atom count line")?;
    ensure!(
        header.trim() == "18" && lines.next().is_some(),
        "Expected one 18-atom XYZ frame with a comment line"
    );
    let mut x = [[0.; 3]; 18];
    for (i, p) in x.iter_mut().enumerate() {
        let row = lines.next().context("Missing atom")?;
        let mut cols = row.split_whitespace();
        ensure!(
            cols.next() == Some(if i < 6 { "C" } else { "H" }),
            "Expected C1..C6 then H pairs in carbon order"
        );
        for c in p {
            *c = cols
                .next()
                .context("Missing Cartesian coordinate")?
                .parse()?;
        }
    }
    Ok(x)
}

pub(super) fn read_xyz(path: &Path) -> Result<Coordinates> {
    let mut data = String::new();
    fs::File::open(path)?
        .take(65537)
        .read_to_string(&mut data)?;
    ensure!(data.len() <= 65536, "XYZ input exceeds 64 KiB");
    let mut lines = data.lines();
    let x = parse_xyz_frame(&mut lines)?;
    ensure!(
        lines.all(|s| s.trim().is_empty()),
        "Only a single XYZ frame is supported"
    );
    Ok(x)
}

pub(super) fn load_xyz_frame(model: &Model, path: &Path) -> Result<Frame> {
    let coords = read_xyz(path)?;
    Frame::at(model, coords)
        .context("Outside the local chair geometry limits or incorrect atom order")
}

pub(super) fn read_run_dir(model: &Model, dir: &Path) -> Result<Vec<Frame>> {
    let xyz_path = dir.join("cyclohexane.xyz");
    ensure!(
        xyz_path.is_file(),
        "Missing cyclohexane.xyz in selected run folder"
    );
    let mut data = String::new();
    fs::File::open(&xyz_path)
        .with_context(|| format!("Failed to open {}", xyz_path.display()))?
        .take(MAX_RUN_XYZ_BYTES + 1)
        .read_to_string(&mut data)?;
    ensure!(
        data.len() as u64 <= MAX_RUN_XYZ_BYTES,
        "cyclohexane.xyz exceeds maximum supported size"
    );
    let mut lines = data.lines().peekable();
    let mut frames = Vec::new();
    while let Some(&line) = lines.peek() {
        if line.trim().is_empty() {
            lines.next();
            continue;
        }
        ensure!(
            frames.len() <= MAX_STEPS,
            "Run exceeds maximum of {} frames",
            MAX_STEPS + 1
        );
        let step = frames.len();
        let coords = parse_xyz_frame(&mut lines)
            .with_context(|| format!("Invalid XYZ data at frame {step}"))?;
        let mut frame = Frame::at(model, coords).with_context(|| {
            format!("Frame {step} is outside the local chair geometry limits or atom order")
        })?;
        frame.step = step;
        frames.push(frame);
    }
    ensure!(!frames.is_empty(), "No frames found in cyclohexane.xyz");
    reconstruct_velocities(&mut frames);
    Ok(frames)
}

pub fn run(args: Args) -> Result<()> {
    ensure!(args.steps <= MAX_STEPS, "Maximum {MAX_STEPS} steps per run");
    let model = Model::load();
    let start = if let Some(input) = &args.xyz {
        load_xyz_frame(&model, input)?
    } else {
        Frame::start(&model, args.temperature).context("Initial temperature must be 50 to 450 K")?
    };
    let mut frames = vec![start];
    for step in 1..=args.steps {
        let next = frames
            .last()
            .unwrap()
            .next(&model)
            .with_context(|| format!("Geometry guard stopped step {step}"))?;
        frames.push(next);
    }
    let last = frames.last().unwrap();
    let value = json!({
        "scope":"C6H12 isolated chair, PBE/def2-SVP, local model",
        "model_sha256":hash(),"steps":args.steps,"time_fs":last.time(),
        "potential_eV":last.potential,"force_eV_A":last.f,"mean_cc_A":last.mean_cc(),
        "delta_total_meV":1000.*(last.total()-frames[0].total()),
        "initial_internal_K":if args.xyz.is_some(){None}else{Some(args.temperature)},
        "out":args.out,
    });
    if let Some(out) = &args.out {
        export(out, &frames)?;
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn hash() -> String {
    crate::study_bundle::sha256_hex(include_bytes!("cyclohexane.bin"))
}
pub(super) fn export(dir: &Path, frames: &[Frame]) -> Result<()> {
    let first = frames.first().context("Empty trajectory")?;
    validate_output_dir(dir, false).context("Choose a new export directory")?;
    let parent = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::Builder::new()
        .prefix(".dance-deepmd-")
        .tempdir_in(parent)?;
    let stage = tmp.path();
    let mut xyz = BufWriter::new(fs::File::create_new(stage.join("cyclohexane.xyz"))?);
    let mut csv = BufWriter::new(fs::File::create_new(stage.join("observables.csv"))?);
    writeln!(
        csv,
        "step,time_fs,potential_eV,kinetic_eV,total_eV,delta_total_meV,internal_K,mean_cc_A,chair"
    )?;
    for fr in frames {
        writeln!(xyz,"18\nProperties=species:S:1:pos:R:3:forces:R:3 time_fs={:.1} energy={:.12} pbc=\"F F F\"",fr.time(),fr.potential)?;
        for (j, (p, f)) in fr.x.iter().zip(&fr.f).enumerate() {
            writeln!(
                xyz,
                "{} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10}",
                if j < 6 { "C" } else { "H" },
                p[0],
                p[1],
                p[2],
                f[0],
                f[1],
                f[2]
            )?;
        }
        writeln!(
            csv,
            "{},{:.1},{:.12},{:.12},{:.12},{:.8},{:.6},{:.8},{:.8}",
            fr.step,
            fr.time(),
            fr.potential,
            fr.kinetic(),
            fr.total(),
            1000. * (fr.total() - first.total()),
            fr.temperature(),
            fr.mean_cc(),
            chair(&fr.x)
        )?;
    }
    xyz.flush()?;
    csv.flush()?;
    drop(xyz);
    drop(csv);
    let meta = json!({
        "format":"cyclohexane-se-a/1","model_sha256":hash(),"reference":"PySCF DF-RKS PBE/def2-SVP",
        "domain":"Neutral isolated C6H12 near a chair only. No barrier, equilibrium or reaction inference.",
        "frames":frames.len(),"timestep_fs":DT,"internal_dof":48,
        "initial_internal_K":first.temperature(),
        "units":{"x":"angstrom","f":"eV/angstrom","energy":"eV"},
        "method":if frames.len()>1 {"NVE velocity Verlet"} else {"single frame"}
    });
    fs::write(
        stage.join("metadata.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Deepmd,
        name: "Particle/Dance · DeePMD Cyclohexane".to_string(),
        preset: Some("cyclohexane-se-a".to_string()),
        backend: "deepmd".to_string(),
        seeds: vec![0],
        steps: frames.len().saturating_sub(1) as u64,
        units: "physical".to_string(),
        length_unit: Some("angstrom".to_string()),
        energy_unit: Some("eV".to_string()),
        binary_version: env!("CARGO_PKG_VERSION").to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts: StudyArtifacts {
            metadata_json: Some("metadata.json".to_string()),
            observables_csv: Some("observables.csv".to_string()),
            trajectory_xyz: Some("cyclohexane.xyz".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
        failed_runs: Vec::new(),
        execution: None,
    };
    write_manifest_json(stage, &manifest)?;
    seal_bundle(
        stage,
        "Particle/Dance · DeePMD Cyclohexane",
        "Neutral isolated C6H12 near a chair only (cyclohexane-se-a/1).",
    )?;
    publish_staged_dir(stage, dir, false).context("publish DeePMD bundle")?;
    Ok(())
}
