use super::*;
use crate::study_bundle::sha256_file;
use std::{fs, time::Instant};

fn check_study_package(dir: &std::path::Path, study: &study::Study) {
    let manifest = crate::studio::bundle::read_manifest_v2(dir).unwrap();
    assert_eq!(
        manifest.study_kind,
        crate::study_bundle::StudyKind::Umbrella
    );
    assert_eq!(manifest.seeds, [study.settings.seed]);
    assert_eq!(
        manifest.artifacts.profile_json.as_deref(),
        Some("profile.json")
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("ro-crate-metadata.json")).unwrap()).unwrap();
    let entries = metadata["@graph"][1]["hasPart"].as_array().unwrap();
    let sums = fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
    assert_eq!(sums.lines().count(), entries.len() + 1);
    for item in entries {
        let name = item["@id"].as_str().unwrap();
        let hash = sha256_file(&dir.join(name)).unwrap();
        assert!(sums.lines().any(|line| line == format!("{hash}  {name}")));
    }
    for name in ["manifest.json", "windows.csv", "profile.json", "index.html"] {
        assert!(entries.iter().any(|item| item["@id"] == name));
    }
    let sidecar = entries.iter().any(|item| item["@id"] == "windows.csv.json");
    assert_eq!(sidecar, dir.join("windows.csv.json").is_file());
    let ro_hash = sha256_file(&dir.join("ro-crate-metadata.json")).unwrap();
    assert!(sums.contains(&format!("{ro_hash}  ro-crate-metadata.json")));
}

#[test]
fn templates_use_real_windows_and_export_frozen_data_without_clobbering() {
    for source in [Source::Well, Source::Pair] {
        let data = Dataset::load(source).unwrap();
        let study = data
            .analyze(data.settings.clone(), &AtomicBool::new(false))
            .unwrap();
        assert_eq!(study.profile["source"]["generator"], "OpenMM");
        assert_eq!(study.profile["windows"].as_array().unwrap().len(), 13);
        assert_eq!(study.histograms.len(), 13);
        let parent = tempfile::tempdir().unwrap();
        let mut checks = Checks::default();
        assert!(checks.attach(&study, &study.path, false).is_err());
        assert!(checks.attach(&study, &study.path, true).is_err());
        let first = study::save(parent.path(), &data, &study, &checks).unwrap();
        let next = study::save(parent.path(), &data, &study, &checks).unwrap();
        assert_ne!(first, next);
        let dir = first.parent().unwrap();
        check_study_package(dir, &study);
        let exported = dir.join("windows.csv");
        assert_eq!(study.profile["sha256"], sha256_file(&exported).unwrap());
        let snapshot = Dataset::load(Source::File(exported.clone())).unwrap();
        fs::write(&exported, "changed").unwrap();
        assert_eq!(sha256_file(&snapshot.csv).unwrap(), study.profile["sha256"]);
        assert!(dir.join("windows.csv.json").is_file());
        assert!(dir.join("SHA256SUMS.txt").is_file());
    }
}

#[test]
fn cancelled_wham_does_not_return_a_result() {
    let data = Dataset::load(Source::Well).unwrap();
    let result = data.analyze(data.settings.clone(), &AtomicBool::new(true));
    assert!(result.err().unwrap().to_string().contains("cancelled"));
}

#[test]
fn subsetting_filters_observations_updates_digests_and_validates_invariants() {
    let data = Dataset::load(Source::Well).unwrap();
    let full = data
        .analyze(data.settings.clone(), &AtomicBool::new(false))
        .unwrap();
    let full_count: u64 = full.profile["windows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["count"].as_u64().unwrap())
        .sum();
    let mut sub = data.settings.clone();
    sub.discard_mode = study::DiscardMode::Percent;
    sub.discard_percent = 10;
    sub.excluded.insert(data.window_labels[0].clone());
    let subset = data.analyze(sub.clone(), &AtomicBool::new(false)).unwrap();
    assert!(subset.subsetted);
    assert_eq!(subset.profile["windows"].as_array().unwrap().len(), 12);
    assert_eq!(subset.histograms.len(), 12);
    assert_ne!(subset.profile["sha256"], full.profile["sha256"]);
    let sub_count: u64 = subset.profile["windows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["count"].as_u64().unwrap())
        .sum();
    assert!(sub_count < full_count);

    let parent = tempfile::tempdir().unwrap();
    let exported = study::save(parent.path(), &data, &subset, &Checks::default()).unwrap();
    let dir = exported.parent().unwrap();
    check_study_package(dir, &subset);
    assert_eq!(
        subset.profile["sha256"],
        sha256_file(&dir.join("windows.csv")).unwrap()
    );
    assert!(!dir.join("windows.csv.json").exists());

    // Excluding almost all windows must fail cleanly.
    let mut bad_excl = data.settings.clone();
    for label in data.window_labels.iter().skip(1) {
        bad_excl.excluded.insert(label.clone());
    }
    assert!(data
        .analyze(bad_excl, &AtomicBool::new(false))
        .err()
        .unwrap()
        .to_string()
        .contains("at least 2 active windows"));

    // Discarding all rows must fail cleanly.
    let mut bad_discard = data.settings.clone();
    bad_discard.discard_mode = study::DiscardMode::Rows;
    bad_discard.discard_rows = 1_000_000;
    assert!(data
        .analyze(bad_discard, &AtomicBool::new(false))
        .err()
        .unwrap()
        .to_string()
        .contains("samples left"));
}

#[test]
fn rerun_preserves_baseline_and_compatible_mbar_check() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    let study = panel.study.clone().unwrap();
    panel.pin_current_baseline(UiLang::En);
    assert!(panel.baseline.is_some());

    // Attach a synthetic compatible MBAR check.
    let mbar_doc = serde_json::json!({
        "schema": "particle-umbrella-mbar/1",
        "sha256": study.profile["sha256"],
        "min": study.profile["min"],
        "max": study.profile["max"],
        "comparison": {"passed": true},
        "bins": study.profile["bins"],
    });
    let dir = tempfile::tempdir().unwrap();
    let mbar_path = dir.path().join("mbar.json");
    fs::write(&mbar_path, serde_json::to_vec(&mbar_doc).unwrap()).unwrap();
    panel.checks.attach(&study, &mbar_path, false).unwrap();
    assert!(panel.checks.mbar.is_some());

    let saved = study::save(
        dir.path(),
        panel.data.as_ref().unwrap(),
        &study,
        &panel.checks,
    )
    .unwrap();
    let folder = saved.parent().unwrap();
    check_study_package(folder, &study);
    assert!(folder.join("mbar.json").is_file());
    assert!(fs::read_to_string(folder.join("SHA256SUMS.txt"))
        .unwrap()
        .contains("  mbar.json"));

    // Solver-only rerun preserves pinned baseline and compatible MBAR check.
    panel.draft.tolerance = 1e-8;
    panel.analyze(&ctx);
    idle(&mut panel, &ctx);
    assert!(panel.baseline.is_some());
    assert!(panel.checks.mbar.is_some());

    // Subsetting changes effective CSV digest, detaching stale MBAR while keeping baseline.
    panel.draft.discard_rows = 5;
    panel.analyze(&ctx);
    idle(&mut panel, &ctx);
    assert!(panel.baseline.is_some());
    assert!(panel.checks.mbar.is_none());
}

fn idle(panel: &mut Panel, ctx: &egui::Context) {
    let start = Instant::now();
    while panel.busy() {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(8));
        panel.poll(ctx, UiLang::En);
    }
}

#[test]
fn interactive_change_invalidates_export_until_solver_reruns() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::Zh);
    idle(&mut panel, &ctx);
    assert!(panel.current(), "{:?}", panel.error);
    let original = panel.study.as_ref().unwrap().profile["sha256"].clone();
    panel.draft.bins = 40;
    assert!(!panel.current());
    let dir = tempfile::tempdir().unwrap();
    panel.export(&ctx, dir.path().into());
    assert!(!panel.busy());
    panel.analyze(&ctx);
    idle(&mut panel, &ctx);
    assert!(panel.current());
    assert_eq!(
        panel.study.as_ref().unwrap().profile["bins"]
            .as_array()
            .unwrap()
            .len(),
        40
    );
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Picker::Export,
        path: dir.path().to_owned(),
    });
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    assert!(panel.saved.as_ref().unwrap().is_file());
    let path = dir.path().join("file.csv");
    fs::write(&path, "window,step,cv,center,kappa\ninvalid").unwrap();
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Picker::Import,
        path,
    });
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    assert!(panel.error.is_some());
    assert_eq!(panel.study.as_ref().unwrap().profile["sha256"], original);
}

#[test]
fn both_workspace_pages_render_in_all_languages() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut focus = ModalFocusState::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    for mut lang in UiLang::ALL {
        for (width, tools) in [(1100., false), (1100., true), (510., false), (510., true)] {
            panel.tab = if tools { Tab::Tools } else { Tab::Wham };
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 780.),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                assert!(!panel.show(ui, &mut lang, &mut focus));
            });
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(output.platform_output.accesskit_update.is_some());
        }
    }
}

#[test]
fn tabs_expose_tab_roles_and_live_regions_for_pending_worker_and_error() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut focus = ModalFocusState::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);

    panel.draft.bins = panel.draft.bins.saturating_add(1);
    panel.error = Some("Umbrella test error".into());
    let (_tx, rx) = mpsc::channel();
    panel.worker = Some(Worker {
        rx,
        cancel: Arc::new(AtomicBool::new(false)),
        cancellable: true,
    });

    let mut lang = UiLang::En;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280., 820.),
            )),
            ..Default::default()
        },
        |ui| {
            panel.show(ui, &mut lang, &mut focus);
        },
    );
    out.textures_delta.clear();
    let update = out.platform_output.accesskit_update.unwrap();

    for (label, expected_selected) in [
        ("WHAM profiles", true),
        ("2D landscape", false),
        ("Sampling & validation", false),
    ] {
        let want_toggled = if expected_selected {
            egui::accesskit::Toggled::True
        } else {
            egui::accesskit::Toggled::False
        };
        assert!(
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::Role::Tab
                    && n.label() == Some(label)
                    && n.toggled() == Some(want_toggled)
            }),
            "expected Role::Tab {label:?} with toggled={want_toggled:?}"
        );
    }

    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Status
                && n.live() == Some(egui::accesskit::Live::Polite)
                && n.label().is_some_and(|s| {
                    s.contains("Calculating") && s.contains(UiLang::En.tr(Msg::EnergyPending))
                })
        }),
        "expected polite Role::Status live region for worker and pending warning"
    );
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::Alert
                && n.live() == Some(egui::accesskit::Live::Assertive)
                && n.label() == Some("Umbrella test error")
        }),
        "expected assertive Role::Alert live region for umbrella error banner"
    );
}

#[test]
fn unlinked_controls_expose_programmatic_labels() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut focus = ModalFocusState::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280., 900.));

    let mut run_panel = |panel: &mut Panel| {
        let mut lang = UiLang::En;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ui| {
                panel.show(ui, &mut lang, &mut focus);
            },
        );
        out.textures_delta.clear();
        out.platform_output.accesskit_update.unwrap()
    };

    // 1. cv-unit ComboBox linked to "Coordinate"
    let wham_update = run_panel(&mut panel);
    let label_for = |update: &egui::accesskit::TreeUpdate, node: &egui::accesskit::Node| {
        node.labelled_by()
            .iter()
            .find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, n)| n.value().or_else(|| n.label()))
            })
            .map(ToOwned::to_owned)
    };
    let wham_combos: Vec<_> = wham_update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .map(|(_, n)| (n.label().map(str::to_owned), label_for(&wham_update, n)))
        .collect();
    assert!(
        wham_combos
            .iter()
            .any(|(lbl, lby)| lby.as_deref() == Some("Coordinate")
                || lbl.as_deref() == Some("Coordinate")),
        "cv-unit ComboBox should be labelled_by Coordinate; combos={wham_combos:?}"
    );

    // 2. Tools tab: umbrella-task ComboBox, conditional Last step DragValue, and study-case ComboBox
    panel.tab = Tab::Tools;
    let tools_update = run_panel(&mut panel);
    assert!(
        tools_update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::ComboBox
                && label_for(&tools_update, n).as_deref() == Some("Research task")
        }),
        "umbrella-task ComboBox should be labelled_by Research task"
    );

    panel.tools.choose_distance_with_stop_for_test(1000);
    let dist_update = run_panel(&mut panel);
    assert!(
        dist_update
            .nodes
            .iter()
            .any(|(_, n)| n.role() == egui::Role::SpinButton && n.label() == Some("Last step")),
        "conditional Last step DragValue should expose accessible label"
    );

    panel.tools.choose_study_for_test();
    let study_update = run_panel(&mut panel);
    assert!(
        study_update
            .nodes
            .iter()
            .any(|(_, n)| n.role() == egui::Role::ComboBox && n.label() == Some("Study case")),
        "study-case ComboBox should expose accessible label"
    );
}
