use super::command::{export, load_xyz_frame, read_run_dir};
use super::dynamics::{accepts, chair, Frame};
use super::files::DialogKey;
use super::network::Model;
use super::plot::{frame_index_at_x, y_bounds, Observable, CHAIR_GUARDRAIL};
use super::view::Panel;
use clap::Parser;
use egui::{Pos2, Rect};

#[test]
fn parsing_keeps_single_point_and_dynamics_separate() {
    let parse = |s: &str| crate::cli::Cli::try_parse_from(s.split_ascii_whitespace()).is_ok();
    assert!(parse("app gui --fresh --deepmd --lang zh"));
    assert!(parse("app deepmd --steps 12 --temperature 300"));
    assert!(parse("app deepmd --xyz sample.xyz"));
    assert!(!parse("app gui --deepmd --zao"));
    assert!(!parse("app gui --deepmd --energy"));
    assert!(!parse("app deepmd --xyz sample.xyz --steps 12"));
}
#[test]
fn torch_geometry_and_symmetries() {
    let m = Model::load();
    let a = m.initial;
    assert!(accepts(&a));
    let (e, f) = m.evaluate(&a);
    // Independent DeepPot evaluation at the startup geometry. The model uses
    // coordinates rounded to 8 decimals in the validation JSON.
    assert!((e + 6403.993039016743).abs() < 1e-6);
    assert!((f[0][0] + 0.73669339).abs() < 1e-6);
    let b = a.map(|[x, y, z]| [2. - y, 4. + x, z - 8.]);
    assert!(accepts(&b));
    let (e2, f2) = m.evaluate(&b);
    assert!((e2 - e).abs() < 1e-8);
    for (v, w) in f.iter().zip(f2) {
        assert!((v[0] - w[1]).abs() + (v[1] + w[0]).abs() + (v[2] - w[2]).abs() < 1e-8);
    }
    let mut q = a;
    q.swap(6, 7);
    let (e3, f3) = m.evaluate(&q);
    assert!((e3 - e).abs() < 1e-8);
    assert!((f3[7][2] - f[6][2]).abs() < 1e-8);
    for k in 0..3 {
        assert!(f.iter().map(|v| v[k]).sum::<f64>().abs() < 1e-9);
    }
}
#[test]
fn force_is_negative_energy_gradient() {
    let m = Model::load();
    let (_, f) = m.evaluate(&m.initial);
    for (i, k) in [(0, 0), (1, 2), (7, 1), (16, 2)] {
        let h = 1e-5;
        let mut x = m.initial;
        x[i][k] += h;
        let e1 = m.evaluate(&x).0;
        x[i][k] -= 2. * h;
        let e0 = m.evaluate(&x).0;
        assert!(((e0 - e1) / (2. * h) - f[i][k]).abs() < 1e-5);
    }
}
#[test]
fn integrator_and_limits() {
    let m = Model::load();
    let mut a = Frame::start(&m, 300.).unwrap();
    assert!(Frame::start(&m, 900.).is_none());
    assert!((a.temperature() - 300.).abs() < 1e-8);
    let e0 = a.total();
    for _ in 0..24 {
        a = a.next(&m).unwrap();
        assert!((a.total() - e0).abs() < 0.02);
    }
    assert_eq!(a.time(), 12.);
    a.x[7] = a.x[0];
    assert!(!accepts(&a.x));
    a.x[1][0] = f64::NAN;
    assert!(!accepts(&a.x));
}
#[test]
fn export_refuses_existing_paths() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    let m = Model::load();
    let mut frames = vec![Frame::start(&m, 200.).unwrap()];
    for _ in 0..4 {
        let next = frames.last().unwrap().next(&m).unwrap();
        frames.push(next);
    }
    export(&dir, &frames).unwrap();
    assert!(dir.join("metadata.json").exists());
    assert_eq!(
        std::fs::read_to_string(dir.join("cyclohexane.xyz"))
            .unwrap()
            .lines()
            .count(),
        20 * frames.len()
    );
    let csv = std::fs::read_to_string(dir.join("observables.csv")).unwrap();
    let mut lines = csv.lines();
    assert_eq!(
        lines.next().unwrap(),
        "step,time_fs,potential_eV,kinetic_eV,total_eV,delta_total_meV,internal_K,mean_cc_A,chair"
    );
    for (idx, frame) in frames.iter().enumerate() {
        let row = lines.next().expect("csv row for frame");
        let cols: Vec<&str> = row.split(',').collect();
        assert_eq!(cols.len(), 9, "row {idx} should have 9 columns");
        let exported_chair: f64 = cols[8].parse().unwrap();
        assert!(
            (exported_chair - chair(&frame.x)).abs() < 1e-7,
            "row {idx} chair mismatch: {exported_chair} vs {}",
            chair(&frame.x)
        );
    }
    assert!(lines.next().is_none());
    assert!(export(&dir, &frames).is_err());
}

#[test]
fn load_xyz_and_run_roundtrip_preserve_frames_and_reject_invalid_inputs() {
    let root = tempfile::tempdir().unwrap();
    let m = Model::load();
    let mut frames = vec![Frame::start(&m, 250.).unwrap()];
    for _ in 0..5 {
        let next = frames.last().unwrap().next(&m).unwrap();
        frames.push(next);
    }
    let run_dir = root.path().join("exported");
    export(&run_dir, &frames).unwrap();

    let loaded_run = read_run_dir(&m, &run_dir).unwrap();
    assert_eq!(loaded_run.len(), frames.len());
    for (orig, loaded) in frames.iter().zip(&loaded_run) {
        assert_eq!(orig.step, loaded.step);
        assert!((orig.potential - loaded.potential).abs() < 1e-6);
        assert!((orig.mean_cc() - loaded.mean_cc()).abs() < 1e-6);
        assert!((chair(&orig.x) - chair(&loaded.x)).abs() < 1e-6);
        assert!((orig.temperature() - loaded.temperature()).abs() < 1e-3);
    }

    // Write a single valid 18-atom XYZ file and verify load_xyz_frame.
    let valid_xyz = root.path().join("chair.xyz");
    let mut body = String::from("18\nvalid chair\n");
    for (i, p) in m.initial.iter().enumerate() {
        body.push_str(&format!(
            "{} {:.8} {:.8} {:.8}\n",
            if i < 6 { "C" } else { "H" },
            p[0],
            p[1],
            p[2]
        ));
    }
    std::fs::write(&valid_xyz, &body).unwrap();
    let single = load_xyz_frame(&m, &valid_xyz).unwrap();
    assert_eq!(single.step, 0);
    assert!((single.potential - frames[0].potential).abs() < 1e-6);

    // Invalid atom order should fail.
    let bad_order = root.path().join("bad_order.xyz");
    let bad_body = body.replacen("C ", "H ", 1);
    std::fs::write(&bad_order, bad_body).unwrap();
    assert!(load_xyz_frame(&m, &bad_order).is_err());

    // Out-of-guardrail geometry (collapsed atoms) should fail.
    let collapsed = root.path().join("collapsed.xyz");
    let mut collapsed_body = String::from("18\ncollapsed\n");
    for i in 0..18 {
        collapsed_body.push_str(&format!("{} 0.0 0.0 0.0\n", if i < 6 { "C" } else { "H" }));
    }
    std::fs::write(&collapsed, collapsed_body).unwrap();
    assert!(load_xyz_frame(&m, &collapsed).is_err());

    // Incomplete run directory (missing cyclohexane.xyz) should fail.
    let empty_dir = root.path().join("empty_run");
    std::fs::create_dir(&empty_dir).unwrap();
    assert!(read_run_dir(&m, &empty_dir).is_err());
}

#[test]
fn plot_bounds_and_frame_seeking_cover_all_observables() {
    let (lo, hi) = y_bounds(&[0.55, 0.56], Observable::Chair);
    assert!(lo <= CHAIR_GUARDRAIL.0);
    assert!(hi >= CHAIR_GUARDRAIL.1);

    let (flat_lo, flat_hi) = y_bounds(&[-6403.993], Observable::PotentialEv);
    assert!(flat_hi > flat_lo);

    let rect = Rect::from_min_max(Pos2::new(10.0, 0.0), Pos2::new(110.0, 80.0));
    assert_eq!(frame_index_at_x(10.0, rect, 1), 0);
    assert_eq!(frame_index_at_x(60.0, rect, 1), 0);
    assert_eq!(frame_index_at_x(10.0, rect, 101), 0);
    assert_eq!(frame_index_at_x(60.0, rect, 101), 50);
    assert_eq!(frame_index_at_x(110.0, rect, 101), 100);
    assert_eq!(frame_index_at_x(150.0, rect, 21), 20);
}

fn file_job(panel: &mut Panel, key: DialogKey, path: &std::path::Path) {
    let ctx = egui::Context::default();
    panel.start_file(key, path.to_owned(), &ctx);
    assert!(panel.busy());
    // A second dialog completion cannot replace the outstanding job.
    panel.start_file(DialogKey::LoadRun, path.join("not-a-run"), &ctx);
    assert!(!panel.playing());
    let end = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while panel.busy() {
        panel.poll_file(crate::ui::i18n::UiLang::En);
        assert!(
            std::time::Instant::now() < end,
            "file operation did not complete"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn panel_export_preserves_full_run_and_failed_loads_keep_trajectory() {
    let root = tempfile::tempdir().unwrap();
    let mut panel = Panel::new();
    for _ in 0..8 {
        panel.advance();
    }
    assert_eq!(panel.frames().len(), 9);
    assert_eq!(panel.cursor(), 8);

    // Scrub backward and export with default settings: all 9 frames must be exported.
    panel.set_cursor(2);
    file_job(&mut panel, DialogKey::Export, root.path());
    assert!(!panel.notice_is_error());
    assert!(panel.notice().contains("9 frames"));
    let exported_dir = root.path().join("cyclohexane-deepmd");
    let csv = std::fs::read_to_string(exported_dir.join("observables.csv")).unwrap();
    assert_eq!(csv.lines().count(), 10); // header + 9 frames

    // Enable export_to_cursor and verify only 3 frames (0..=2) are exported.
    panel.set_export_to_cursor(true);
    file_job(&mut panel, DialogKey::Export, root.path());
    assert!(!panel.notice_is_error());
    assert!(panel.notice().contains("3/9 frames"));
    let truncated_dir = root.path().join("cyclohexane-deepmd-2");
    let csv_trunc = std::fs::read_to_string(truncated_dir.join("observables.csv")).unwrap();
    assert_eq!(csv_trunc.lines().count(), 4); // header + 3 frames

    // Attempting to load an invalid XYZ or incomplete folder leaves active trajectory intact.
    let bad_xyz = root.path().join("bad.xyz");
    std::fs::write(&bad_xyz, "3\nbad\nC 0 0 0\n").unwrap();
    file_job(&mut panel, DialogKey::LoadXyz, &bad_xyz);
    assert!(panel.notice_is_error());
    assert_eq!(panel.frames().len(), 9);
    assert_eq!(panel.cursor(), 2);

    let incomplete_dir = root.path().join("incomplete");
    std::fs::create_dir(&incomplete_dir).unwrap();
    file_job(&mut panel, DialogKey::LoadRun, &incomplete_dir);
    assert!(panel.notice_is_error());
    assert_eq!(panel.frames().len(), 9);

    // Loading the full exported run restores all 9 frames and resets cursor to 0.
    file_job(&mut panel, DialogKey::LoadRun, &exported_dir);
    assert!(!panel.notice_is_error());
    assert_eq!(panel.frames().len(), 9);
    assert_eq!(panel.cursor(), 0);

    // Keyboard stepping helpers move cursor cleanly.
    panel.step_forward();
    assert_eq!(panel.cursor(), 1);
    panel.step_backward();
    assert_eq!(panel.cursor(), 0);
}

#[test]
fn panel_renders_all_observables_and_handles_keyboard_stepping() {
    let mut panel = Panel::new();
    for _ in 0..10 {
        panel.advance();
    }
    panel.set_cursor(5);
    let ctx = egui::Context::default();
    let mut lang = crate::ui::i18n::UiLang::En;
    let mut focus = crate::ui::palette::ModalFocusState::default();

    let mut run_frame = |panel: &mut Panel, events: Vec<egui::Event>| {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0))),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            let close = panel.show(ui, &mut lang, &mut focus);
            assert!(!close);
        });
        out.textures_delta.clear();
    };

    for obs in Observable::ALL {
        panel.set_observable(obs);
        run_frame(&mut panel, vec![]);
    }

    // Press ArrowLeft: should pause playback and decrement cursor.
    let before = panel.cursor();
    run_frame(
        &mut panel,
        vec![egui::Event::Key {
            key: egui::Key::ArrowLeft,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert!(!panel.playing());
    assert_eq!(panel.cursor(), before - 1);

    // Press ArrowRight: should stay paused and increment cursor.
    run_frame(
        &mut panel,
        vec![egui::Event::Key {
            key: egui::Key::ArrowRight,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    assert!(!panel.playing());
    assert_eq!(panel.cursor(), before);
}

mod a11y;
