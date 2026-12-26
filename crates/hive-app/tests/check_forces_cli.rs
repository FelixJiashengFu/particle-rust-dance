//! Verify that force diagnostics inspect the requested frame and leave
//! evidence on disk before strict mode signals a discrepancy.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

const CFG: &str = include_str!("../../../tools/examples/coordination.yml");
const XYZ: &str = include_str!("../../../tools/examples/coordination.xyz");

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
