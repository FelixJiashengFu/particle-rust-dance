//! Test the CLI before work starts: successful analysis and rendering must never
//! replace the supplied trajectory, its configuration or a different export.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn command(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

const XYZ: &str = "1\nLattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1 Time=0 Step=0\nA 1 2 0 5\n";

#[test]
fn trajectory_source_and_export_collisions_are_refused_before_writing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let input = dir.join("summary.json");
    let other = dir.join("other.xyz");
    fs::write(&input, XYZ).unwrap();
    fs::write(&other, XYZ).unwrap();
    let cases: &[&[&str]] = &[
        &["analyze", "summary.json", "--out-csv", "summary.json"],
        &["analyze", "summary.json", "--out-dir", "."],
        &[
            "analyze",
            "summary.json",
            "--out-msd",
            "s.csv",
            "--out-csv",
            "s.csv",
        ],
        &[
            "analyze",
            "summary.json",
            "--out-dir",
            "bundle",
            "--out-csv",
            "bundle/msd.csv",
        ],
        &[
            "trajectory",
            "bundle",
            "summary.json",
            "--out-json",
            "summary.json",
        ],
        &[
            "trajectory",
            "structure-factor",
            "summary.json",
            "--out",
            "summary.json",
        ],
        &[
            "trajectory",
            "structure-factor",
            "summary.json",
            "other.xyz",
            "--format",
            "json",
            "--out",
            "other.xyz",
        ],
        &[
            "render",
            "--from-xyz",
            "summary.json",
            "--out",
            "summary.json",
        ],
    ];
    for args in cases {
        let output = command(dir, args);
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && error.contains("conflicts"),
            "{args:?}: {error}"
        );
        assert_eq!(fs::read_to_string(&input).unwrap(), XYZ);
        assert_eq!(fs::read_to_string(&other).unwrap(), XYZ);
        assert_eq!(fs::read_dir(dir).unwrap().count(), 2);
    }
    if fs::hard_link(&input, dir.join("alias.xyz")).is_ok() {
        let out = command(dir, &["analyze", "summary.json", "--out-msd", "alias.xyz"]);
        assert!(!out.status.success());
        assert_eq!(fs::read_to_string(input).unwrap(), XYZ);
    }
}

#[test]
fn a_late_replicate_error_leaves_the_previous_report_untouched() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("one.xyz"), XYZ).unwrap();
    fs::write(dir.join("summary.json"), b"keep").unwrap();
    for (other, expected) in [
        (XYZ.replace("10 0 0 0 10", "12 0 0 0 10"), "cell mismatch"),
        (
            XYZ.replacen("1\n", "2\n", 1) + "A 4 4 0 6\n",
            "composition mismatch",
        ),
    ] {
        fs::write(dir.join("two.xyz"), other).unwrap();
        let out = command(
            dir,
            &[
                "trajectory",
                "structure-factor",
                "one.xyz",
                "two.xyz",
                "--format",
                "json",
                "--out",
                "summary.json",
            ],
        );
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && error.contains(expected) && error.contains("two.xyz"),
            "{error}"
        );
        assert_eq!(fs::read(dir.join("summary.json")).unwrap(), b"keep");
    }
}
