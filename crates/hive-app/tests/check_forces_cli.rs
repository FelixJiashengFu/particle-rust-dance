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
