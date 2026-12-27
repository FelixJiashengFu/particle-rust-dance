//! Verify that force diagnostics inspect the requested frame and leave
//! evidence on disk before strict mode signals a discrepancy.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

const CFG: &str = include_str!("../../../tools/examples/coordination.yml");
const XYZ: &str = include_str!("../../../tools/examples/coordination.xyz");

#[test]
fn repeat_bench_preserves_user_lattice_and_checks_every_final_state() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("in.yml"),
        include_str!("../../../tools/examples/switched-morse.yml"),
    )
    .unwrap();
    let bench = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
            .current_dir(dir)
            .env("RAYON_NUM_THREADS", "2")
            .args([
                "bench",
                "--config",
                "in.yml",
                "--backend",
                "cpu",
                "--warmup",
                "3",
                "--steps",
                "6",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    let args = ["--repeats", "4", "--out-json", "timings.json"];
    let output = bench(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let file = dir.join("timings.json");
    let bytes = fs::read(&file).unwrap();
    let data: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(data["measurements"].as_array().unwrap().len(), 1);
    let row = &data["measurements"][0];
    assert_eq!(row["count"], 216);
    assert_eq!(row["cpu_threads"], 2);
    assert_eq!(row["initial_box"], serde_json::json!([8.0, 8.0, 8.0]));
    let mut samples = row["elapsed_ms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(samples.len(), 4);
    samples.sort_by(f64::total_cmp);
    let median = (samples[1] + samples[2]) * 0.5;
    assert_eq!(row["median_ms"], median);
    assert_eq!(row["ms_per_step"], median / 6.0);
    assert_eq!(row["final_state_sha256"].as_str().unwrap().len(), 64);
    assert!(!bench(&args).status.success());
    assert_eq!(fs::read(file).unwrap(), bytes);
    assert!(!bench(&["--counts", "8"]).status.success());
    assert!(!bench(&["--repeats", "0"]).status.success());
    assert!(!bench(&["--preset", "10_benchmark_100k"]).status.success());
}

/// Both engines tell how often they built the list, and all repeats end in one state.
#[test]
fn bench_counts_the_builds_of_a_neighbor_list() {
    let tmp = tempfile::tempdir().unwrap();
    let example = include_str!("../../../tools/examples/neighbor-list.yml");
    let small = example
        .replace("count: 32768", "count: 1000")
        .replace("34.470955", "10.772174");
    assert!(small.contains("neighborSkin") && !small.contains("32768"));
    fs::write(tmp.path().join("in.yml"), small).unwrap();
    for backend in ["cpu", "gpu"] {
        let name = format!("{backend}.json");
        let output = Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
            .current_dir(tmp.path())
            .args(["bench", "--config", "in.yml", "--backend", backend])
            .args(["--steps", "150", "--repeats", "2", "--out-json", &name])
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&output.stderr);
        if backend == "gpu" && errors.contains("No suitable GPU") {
            eprintln!("Skipping the GPU part: no adapter");
            return;
        }
        assert!(output.status.success(), "{errors}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("neighbor list built"), "{text}");
        let report = fs::read(tmp.path().join(name)).unwrap();
        let data: Value = serde_json::from_slice(&report).unwrap();
        let list = &data["measurements"][0]["neighbor_list"];
        let builds = list["builds"].as_u64().unwrap();
        assert!((1..75).contains(&builds), "{list}");
        assert_eq!(list["longest_row"].is_u64(), backend == "gpu");
    }
}

fn run(path: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(path)
        .args([
            "check-forces",
            "model.yml",
            "--start-from",
            "start.xyz",
            "--strict",
        ])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn monitor_includes_initial_and_tail_frames_without_changing_the_trajectory() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("model.yml"),
        CFG.replace("maxVelocity: 100", "maxVelocity: 1"),
    )
    .unwrap();
    // The first atom starts at the speed threshold, moving against the force.
    fs::write(
        dir.join("start.xyz"),
        XYZ.replace("A 3.00 4.00 4.00 0 ", "A 3.00 4.00 4.00 1 "),
    )
    .unwrap();
    let read = |name: &str| -> Value {
        serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap()
    };
    assert!(run(dir, &["--steps", "11", "--out-json", "plain.json"])
        .status
        .success());
    let plain = read("plain.json");
    assert!(plain.get("monitor").is_none());
    let output = run(
        dir,
        &[
            "--steps",
            "11",
            "--monitor-every",
            "4",
            "--reject-caps",
            "--out-json",
            "guard.json",
        ],
    );
    assert!(!output.status.success());
    let guarded = read("guard.json");
    let m = &guarded["monitor"]["summary"];
    assert_eq!(m["samples"], 4);
    assert_eq!(m["first_near_cap_step"], 0);
    assert_eq!(m["last"]["step"], 11);
    assert_eq!(m["last"]["near_velocity_cap"], 0);
    assert_eq!(m["peak_near_velocity_cap"], 1);
    assert_eq!(guarded["report"], plain["report"]);
    assert_eq!(guarded["report"]["outcome"], "pass");
    assert!(guarded["failures"][0]
        .as_str()
        .unwrap()
        .contains("near a cap"));
    let output = run(
        dir,
        &[
            "--monitor-every",
            "4",
            "--steps",
            "11",
            "--max-energy-change-per-particle",
            "0",
            "--out-json",
            "energy.json",
        ],
    );
    assert!(!output.status.success());
    assert!(read("energy.json")["failures"][0]
        .as_str()
        .unwrap()
        .contains("energy change"));
    assert!(
        run(dir, &["--monitor-every", "3", "--out-json", "initial.json"])
            .status
            .success()
    );
    assert_eq!(read("initial.json")["monitor"]["summary"]["samples"], 1);
    assert!(!run(dir, &["--monitor-every", "0"]).status.success());
    assert!(!run(dir, &["--reject-caps"]).status.success());
    assert!(!run(
        dir,
        &[
            "--monitor-every",
            "1",
            "--steps",
            "2",
            "--max-energy-change-per-particle",
            "NaN"
        ]
    )
    .status
    .success());
}

#[test]
fn force_check_recomputes_imported_frames_writes_once_and_propagates_strict_failures() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let cfg = dir.join("model.yml");
    fs::write(&cfg, CFG).unwrap();
    fs::write(
        dir.join("start.xyz"),
        format!("{}\n{}", XYZ.trim_end(), XYZ),
    )
    .unwrap();
    let args = [
        "--start-frame",
        "0",
        "--ids",
        "2,4",
        "--out-json",
        "results/ok.json",
    ];
    let output = run(dir, &args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let file = dir.join("results/ok.json");
    let bytes = fs::read(&file).unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["start"]["frame"], 0);
    assert_eq!(json["report"]["outcome"], "pass");
    assert_eq!(json["report"]["atoms"][0]["id"], 2);
    assert_eq!(json["report"]["atoms"][1]["id"], 4);
    assert_eq!(
        json["report"]["bulk"]["pressure"].as_array().unwrap().len(),
        6
    );
    assert!(!run(dir, &args).status.success());
    assert_eq!(fs::read(&file).unwrap(), bytes);
    assert!(!run(dir, &["--displacement", "NaN"]).status.success());
    assert!(!run(dir, &["--ids", "12"]).status.success());
    assert!(!run(dir, &["--out-json", "model.yml"]).status.success());
    assert_eq!(fs::read_to_string(&cfg).unwrap(), CFG);

    fs::write(cfg, CFG.replace("tersoff_conservative", "tersoff_simple")).unwrap();
    let output = run(dir, &["--out-json", "fail.json"]);
    assert!(!output.status.success());
    let json: Value = serde_json::from_slice(&fs::read(dir.join("fail.json")).unwrap()).unwrap();
    assert_eq!(json["start"]["frame"], 1);
    assert_eq!(json["report"]["outcome"], "mismatch");
    assert!(json["report"]["max_force_error"].as_f64().unwrap() > 0.7);
}

/// A thermostat changes the energy on purpose. The bound then applies to the energy less the heat.
#[test]
fn the_energy_bound_of_a_canonical_run_leaves_out_the_heat() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let fluid = include_str!("../../../tools/examples/lj-fluid.yml").replace(
        "integrator: langevin",
        "integrator: velocityVerlet\n  thermostat: velocityRescale\n  thermostatTau: 0.05\n  initTemperature: 2",
    );
    fs::write(dir.join("fluid.yml"), fluid).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(dir)
        .args([
            "check-forces",
            "fluid.yml",
            "--backend",
            "cpu",
            "--steps",
            "100",
        ])
        .args([
            "--sample",
            "2",
            "--monitor-every",
            "10",
            "--out-json",
            "out.json",
        ])
        .args(["--max-energy-change-per-particle", "0.02"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("Conserved energy | peak |dH|/N"), "{text}");
    let report: Value = serde_json::from_slice(&fs::read(dir.join("out.json")).unwrap()).unwrap();
    let monitor = &report["monitor"]["summary"];
    let number = |key: &str| monitor[key].as_f64().unwrap();
    assert!(number("max_energy_change_per_particle") > 0.3, "{monitor}");
    assert!(
        number("max_conserved_change_per_particle") < 0.02,
        "{monitor}"
    );
    assert!(monitor["last"]["conserved_energy"].is_f64());
}
