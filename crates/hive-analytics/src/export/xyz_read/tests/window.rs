//! Limits on an explicitly filtered trajectory apply to retained samples.
use std::io::{Cursor, Write};

use flate2::{write::GzEncoder, Compression};

use super::super::*;

fn frame(step: u64, name: &str) -> String {
    format!("1\nProperties=species:S:1:pos:R:3 Step={step}\n{name} {step} 1 0\n")
}

#[test]
fn the_window_keeps_global_frame_numbers_times_and_species_metadata() {
    let text = frame(40, "Ar") + &frame(3, "Ne") + &frame(7, "Ar") + &frame(2, "Xe");
    let dir = tempfile::tempdir().unwrap();
    for gzip in [false, true] {
        let file = dir.path().join("samples.xyz");
        if gzip {
            let mut w = GzEncoder::new(std::fs::File::create(&file).unwrap(), Compression::fast());
            w.write_all(text.as_bytes()).unwrap();
            w.finish().unwrap();
        } else {
            std::fs::write(&file, &text).unwrap();
        }
        let frames = read_extended_xyz_window(&file, Some(3), Some(7), Some(0)).unwrap();
        assert_eq!(frames.len(), 1);
        let snap = &frames[0].snapshot;
        assert_eq!((snap.step, snap.sim_time), (3, 41.));
        assert_eq!(&*snap.species_names, ["Ar", "Ne", "Xe"]);
        assert_eq!(snap.types, [1]);
        let frames = read_extended_xyz_window(&file, Some(3), Some(7), None).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].snapshot.step, 7);
        assert_eq!(frames[1].snapshot.sim_time, 42.);
        assert!(read_extended_xyz_window(&file, Some(5), Some(4), None).is_err());
        let err = read_extended_xyz_window(&file, Some(50), None, None).unwrap_err();
        assert!(format!("{err:#}").contains("available steps: 2..=40"));
    }
}

#[test]
fn skipped_frames_do_not_consume_the_selected_budget_but_are_still_validated() {
    let limits = Limits {
        frames: 2,
        particles: 2,
        bytes: 2048,
    };
    let read = |text: &str| {
        parse_selected(
            Cursor::new(text),
            &limits,
            Selection::Window {
                steps: StepWindow::new(Some(1), Some(2)).unwrap(),
                through: None,
            },
            "sample",
        )
    };
    let text = frame(0, "Ar") + &frame(1, "Ar") + &frame(2, "Ar") + &frame(3, "Ar");
    let (_, frames) = read(&text).unwrap();
    assert_eq!(frames.len(), 2);
    assert!(
        format!("{:#}", read(&(text.clone() + &frame(1, "Ar"))).unwrap_err())
            .contains("frame count")
    );
    let bad = text.replace("Ar 0 1 0", "Ar NaN 1 0");
    assert!(format!("{:#}", read(&bad).unwrap_err()).contains("line 3"));
    let truncated = text + "2\n\nNe 1 2 0\n";
    let (_, frames) = read(&truncated).unwrap();
    assert_eq!(&*frames[0].snapshot.species_names, ["Ar"]);
}

#[test]
fn a_small_window_can_be_selected_beyond_the_full_trajectory_frame_cap() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut text = "1\n\nA 1 2 0\n".repeat(MAX_TRAJECTORY_FRAMES + 3);
    text.push_str("1\n\nA 0 2 0\n");
    std::fs::write(file.path(), text).unwrap();
    assert!(read_extended_xyz_frames(file.path()).is_err());
    let start = MAX_TRAJECTORY_FRAMES as u64;
    let selected = read_extended_xyz_window(file.path(), Some(start), None, Some(1)).unwrap();
    assert_eq!(selected.len(), 2);
    assert_eq!(selected[1].snapshot.step, start + 1);
    assert!(read_extended_xyz_window(file.path(), Some(0), None, None).is_err());
}
