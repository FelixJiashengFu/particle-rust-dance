//! Tests for persistent Lab sessions, Studio sync banner, frame-0 pinning,
//! missing-reference deformation hints, and non-blocking Lab file loaders.
use super::super::*;
use crate::history::{estimate_snapshot_bytes, SnapshotHistory};
use hive_analytics::local::MAX_LAB_PARTICLES;
use hive_core::{find_preset, CpuSimulation};

fn wait_job(lab: &mut Laboratory) {
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::En);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);
}

#[test]
fn snapshot_history_pins_frame_zero_across_eviction_and_caps_large_runs() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    let f0 = Arc::new(sim.snapshot());
    let single_bytes = estimate_snapshot_bytes(&f0);
    let mut hist = SnapshotHistory::new(single_bytes * 2 + 64, 10);

    hist.push(Arc::clone(&f0));
    for _ in 0..5 {
        sim.step(10);
        hist.push(Arc::new(sim.snapshot()));
    }

    // Ring buffer evicted frame 0, but pinned initial_frame still points to frame 0.
    assert!(hist.len() <= 2);
    assert!(hist.frames_vec().iter().all(|f| f.step > 0));
    let pinned = hist.initial_frame().expect("frame 0 must remain pinned");
    assert!(Arc::ptr_eq(&pinned, &f0));
    assert_eq!(pinned.step, 0);

    // load_trajectory also pins its first frame.
    let f_a = Arc::new(sim.snapshot());
    sim.step(10);
    let f_b = Arc::new(sim.snapshot());
    hist.load_trajectory([Arc::clone(&f_a), Arc::clone(&f_b)]);
    assert!(Arc::ptr_eq(&hist.initial_frame().unwrap(), &f_a));

    // clear resets the pinned reference.
    hist.clear();
    assert!(hist.initial_frame().is_none());

    // Snapshots exceeding MAX_LAB_PARTICLES are not pinned to avoid wasting memory.
    let mut huge = (*f0).clone();
    let extra = MAX_LAB_PARTICLES + 1;
    huge.positions.resize(extra, [0.0; 3]);
    huge.velocities.resize(extra, [0.0; 3]);
    huge.forces.resize(extra, [0.0; 3]);
    huge.potential_energies.resize(extra, 0.0);
    huge.unwrapped_positions.resize(extra, [0.0; 3]);
    huge.types.resize(extra, 0);
    huge.orig_ids = (0..extra as u32).collect();
    huge.local_counts.resize(extra, 0.0);
    let mut big_hist = SnapshotHistory::default();
    big_hist.push(Arc::new(huge));
    assert!(big_hist.initial_frame().is_none());
}

#[test]
fn persistent_session_preserves_state_and_detects_studio_model_change() {
    let ctx = egui::Context::default();
    let preset_a = find_preset("21").unwrap();
    let cfg_a = parse_yaml_config(preset_a.yaml).unwrap();
    let mut sim_a = CpuSimulation::new(&cfg_a, 42);
    let f0 = Arc::new(sim_a.snapshot());
    sim_a.step(15);
    let f1 = Arc::new(sim_a.snapshot());

    let mut lab = Laboratory::new(
        cfg_a.clone(),
        Some(preset_a.id.into()),
        Some(Arc::clone(&f1)),
        Some(Arc::clone(&f0)),
        42,
    );
    lab.edit.edits = 2;
    lab.plan.steps = 8;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 6;
    lab.start(&ctx, Work::Capture, UiLang::En).unwrap();
    wait_job(&mut lab);
    lab.ruler.0 = vec![0, 1];
    let captured_map = &lab.frame.as_ref().unwrap().map;
    assert_eq!(captured_map.step, 15);
    assert_eq!(captured_map.reference_step, Some(0));
    assert!(captured_map.sites.iter().any(|s| s.shift.is_some()));
    assert!(captured_map.sites.iter().any(|s| s.d2_min.is_some()));

    // Reopening with the same Studio model updates live/reference without dropping Lab state.
    sim_a.step(10);
    let f2 = Arc::new(sim_a.snapshot());
    lab.sync_from_studio(
        cfg_a,
        Some(preset_a.id.into()),
        Some(Arc::clone(&f2)),
        Some(Arc::clone(&f0)),
        42,
    );
    assert!(lab.pending_studio_sync.is_none());
    assert_eq!(lab.edit.edits, 2);
    assert_eq!(lab.plan.steps, 8);
    assert_eq!(lab.ruler.0, vec![0, 1]);
    assert_eq!(lab.live.as_ref().unwrap().step, 25);

    // Switching Studio to a different preset queues the non-destructive sync banner
    // without clobbering the active Lab session's snapshots (even if incoming live is None).
    let preset_b = find_preset("22").unwrap();
    let cfg_b = parse_yaml_config(preset_b.yaml).unwrap();
    lab.sync_from_studio(cfg_b, Some(preset_b.id.into()), None, None, 99);
    assert!(lab.pending_studio_sync.is_some());
    assert_eq!(lab.edit.edits, 2);
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &f2));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &f0));

    // Banner renders cleanly at minimum 960px width across all supported locales.
    for mut lang in UiLang::ALL {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 720.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        out.textures_delta.clear();
    }
}

fn click_lab_button(ctx: &egui::Context, lab: &mut Laboratory, label: &str) {
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280., 800.));
    let mut lang = UiLang::En;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            lab.show(ui, &mut lang, false, false);
        },
    );
    out.textures_delta.clear();
    let pos = out
        .platform_output
        .accesskit_update
        .as_ref()
        .and_then(|u| {
            u.nodes.iter().find_map(|(_, n)| {
                (n.role() == egui::accesskit::Role::Button && n.label() == Some(label))
                    .then(|| n.bounds())
                    .flatten()
                    .map(|b| egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32))
            })
        })
        .unwrap_or_else(|| panic!("Expected button {label:?} in Lab UI"));

    let mut press = egui::RawInput {
        screen_rect: Some(screen),
        ..Default::default()
    };
    press.events.push(egui::Event::PointerMoved(pos));
    press.events.push(egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    let mut out = ctx.run_ui(press, |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();

    let mut release = egui::RawInput {
        screen_rect: Some(screen),
        ..Default::default()
    };
    release.events.push(egui::Event::PointerMoved(pos));
    release.events.push(egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    let mut out = ctx.run_ui(release, |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
}

#[test]
fn studio_sync_banner_stages_snapshots_across_keep_and_sync() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let preset_a = find_preset("21").unwrap();
    let cfg_a = parse_yaml_config(preset_a.yaml).unwrap();
    let mut sim_a = CpuSimulation::new(&cfg_a, 42);
    let fa0 = Arc::new(sim_a.snapshot());
    sim_a.step(10);
    let fa1 = Arc::new(sim_a.snapshot());
    sim_a.step(10);
    let fa2 = Arc::new(sim_a.snapshot());

    let preset_b = find_preset("22").unwrap();
    let cfg_b = parse_yaml_config(preset_b.yaml).unwrap();
    let mut sim_b = CpuSimulation::new(&cfg_b, 99);
    let fb0 = Arc::new(sim_b.snapshot());
    sim_b.step(12);
    let fb1 = Arc::new(sim_b.snapshot());
    sim_b.step(8);
    let fb2 = Arc::new(sim_b.snapshot());

    let preset_c = builtin_presets()
        .iter()
        .find(|p| p.id != preset_a.id && p.id != preset_b.id && p.id != "10_benchmark_100k")
        .unwrap();
    let cfg_c = parse_yaml_config(preset_c.yaml).unwrap();
    let mut sim_c = CpuSimulation::new(&cfg_c, 123);
    let fc0 = Arc::new(sim_c.snapshot());
    sim_c.step(5);
    let fc1 = Arc::new(sim_c.snapshot());

    let mut lab = Laboratory::new(
        cfg_a.clone(),
        Some(preset_a.id.into()),
        Some(Arc::clone(&fa1)),
        Some(Arc::clone(&fa0)),
        42,
    );
    let orig_fp = lab.studio_fingerprint.clone();

    // Model mismatch preserves active snapshots and stages incoming snapshots.
    lab.sync_from_studio(
        cfg_b.clone(),
        Some(preset_b.id.into()),
        Some(Arc::clone(&fb1)),
        Some(Arc::clone(&fb0)),
        99,
    );
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fa1));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fa0));
    let pending = lab.pending_studio_sync.as_ref().unwrap();
    assert!(Arc::ptr_eq(pending.live.as_ref().unwrap(), &fb1));
    assert!(Arc::ptr_eq(pending.reference.as_ref().unwrap(), &fb0));

    // Clicking Keep Session suppresses the banner for model B without mutating studio_fingerprint
    // or clobbering snapshots.
    click_lab_button(&ctx, &mut lab, UiLang::En.tr(Msg::LabKeepSession));
    assert!(lab.pending_studio_sync.is_none());
    assert_eq!(lab.studio_fingerprint, orig_fp);
    assert!(lab.dismissed_studio_fingerprint.is_some());
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fa1));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fa0));

    // Reopening against the same dismissed Studio model keeps the banner hidden and snapshots intact.
    lab.sync_from_studio(
        cfg_b.clone(),
        Some(preset_b.id.into()),
        Some(Arc::clone(&fb2)),
        Some(Arc::clone(&fb0)),
        99,
    );
    assert!(lab.pending_studio_sync.is_none());
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fa1));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fa0));

    // Switching Studio to a third model re-shows the banner without clobbering snapshots.
    lab.sync_from_studio(
        cfg_c,
        Some(preset_c.id.into()),
        Some(Arc::clone(&fc1)),
        Some(Arc::clone(&fc0)),
        123,
    );
    assert!(lab.pending_studio_sync.is_some());
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fa1));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fa0));

    // Returning Studio to the original model resumes snapshot refreshes and clears dismissal.
    lab.sync_from_studio(
        cfg_a,
        Some(preset_a.id.into()),
        Some(Arc::clone(&fa2)),
        Some(Arc::clone(&fa0)),
        42,
    );
    assert!(lab.pending_studio_sync.is_none());
    assert!(lab.dismissed_studio_fingerprint.is_none());
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fa2));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fa0));

    // Switching back to model B now queues the banner again, and Sync to Studio adopts staged snapshots.
    lab.sync_from_studio(
        cfg_b,
        Some(preset_b.id.into()),
        Some(Arc::clone(&fb2)),
        Some(Arc::clone(&fb0)),
        99,
    );
    assert!(lab.pending_studio_sync.is_some());
    click_lab_button(&ctx, &mut lab, UiLang::En.tr(Msg::LabSyncStudio));
    wait_job(&mut lab);
    assert!(lab.pending_studio_sync.is_none());
    assert!(lab.dismissed_studio_fingerprint.is_none());
    assert_eq!(lab.id.as_deref(), Some(preset_b.id));
    assert_eq!(lab.seed, 99);
    assert!(Arc::ptr_eq(lab.live.as_ref().unwrap(), &fb2));
    assert!(Arc::ptr_eq(lab.reference.as_ref().unwrap(), &fb0));
    assert_eq!(lab.frame.as_ref().unwrap().map.step, fb2.step);
}

#[test]
fn missing_reference_shows_explicit_hint_on_displacement_and_nonaffinity() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    sim.step(10);
    let live = Arc::new(sim.snapshot());

    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), Some(live), None, 7);
    lab.start(&ctx, Work::Capture, UiLang::En).unwrap();
    wait_job(&mut lab);

    for mode in [Paint::Displacement, Paint::Nonaffinity] {
        lab.mode = mode;
        let mut lang = UiLang::En;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280., 800.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        out.textures_delta.clear();
        let hint = UiLang::En.tr(Msg::LabNoReference);
        let found = out
            .platform_output
            .accesskit_update
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .any(|(_, n)| n.label() == Some(hint) || n.value() == Some(hint));
        assert!(found, "Expected missing-reference hint for {mode:?}");
    }
}

#[test]
fn dialog_selection_loads_yaml_and_study_via_background_worker() {
    let ctx = egui::Context::default();
    let preset = find_preset("21").unwrap();
    let cfg = parse_yaml_config(preset.yaml).unwrap();
    let mut lab = Laboratory::new(cfg.clone(), Some(preset.id.into()), None, None, 42);

    let dir = tempfile::tempdir().unwrap();
    let yaml_path = dir.path().join("custom.yml");
    std::fs::write(&yaml_path, preset.yaml).unwrap();

    lab.dialogs.mark_active(LabDialog::OpenYaml);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::OpenYaml,
        path: yaml_path,
    });
    lab.poll_dialogs(&ctx);
    wait_job(&mut lab);
    assert!(lab.frame.is_some());
    assert!(lab.id.is_none());

    // Export a study and reload it through the OpenStudy dialog channel.
    let mut plan = Plan::new(&cfg);
    plan.steps = 4;
    plan.discard = 2;
    plan.samples = 2;
    plan.seeds = vec![17];
    plan.order = 5;
    let study = crate::lab::study::run_with_provenance(
        &cfg,
        plan,
        crate::lab::provenance::ProvenanceInput::default(),
        &|_, _| true,
    )
    .unwrap();
    let study_dir = dir.path().join("study-bundle");
    crate::lab::export::write_study(&study, &study_dir).unwrap();

    lab.dialogs.mark_active(LabDialog::OpenStudy);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::OpenStudy,
        path: study_dir,
    });
    lab.poll_dialogs(&ctx);
    wait_job(&mut lab);
    assert!(lab.scan);
    assert!(lab.show_example);
    assert_eq!(lab.last.as_ref().unwrap().name, study.name);
}
