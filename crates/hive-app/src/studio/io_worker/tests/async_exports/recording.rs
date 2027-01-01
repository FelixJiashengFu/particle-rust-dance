use super::super::*;
use super::make_live_session;

#[test]
fn recording_finalize_and_flush_for_exit_drain_cleanly() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.state.runtime.is_recording());

    // Stop recording should return quickly without blocking, and drain via poll_draining_recordings.
    let t0 = Instant::now();
    assert!(session.io.stop_recording(&mut session.state));
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "stop_recording must not block the UI thread"
    );
    assert!(session.io.has_draining_recordings());
    drain_exports_for_test(&mut session, &ctx);
    assert!(!session.io.has_draining_recordings());

    // Start a second recording and a pending export, then verify flush_for_exit drains both.
    let rec_dir_2 = dir.path().join("rec2");
    std::fs::create_dir_all(&rec_dir_2).unwrap();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir_2.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    let yaml_path = dir.path().join("exit_flush.yml");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SaveYaml,
            path: yaml_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    session.io.flush_for_exit();
    assert!(yaml_path.exists());
}

#[test]
fn recording_reports_error_toast_with_written_and_dropped_counts_and_drains_tail() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec_drops");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    let (paused_worker, gate) = PngEncodeWorker::spawn_paused(1).expect("spawn paused worker");
    session.io.set_recording_worker_for_test(paused_worker);

    let frame = hive_gpu::CompletedFrame {
        width: 2,
        height: 2,
        pixels: [90u8, 140, 200, 255].repeat(4),
    };
    // First frame fills the capacity-1 worker; second frame hits QueueFull and is counted as dropped.
    session.io.enqueue_captured_frames(
        &mut session.state,
        vec![frame.clone(), frame.clone()],
        None,
    );
    // Queue an in-flight tail frame in the staging ring while the worker channel is still full.
    session.io.push_test_ring_frame(frame);

    let t0 = Instant::now();
    assert!(session.io.stop_recording(&mut session.state));
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "stop_recording must stay non-blocking even when channel is full with tail frames"
    );
    drop(gate);
    drain_exports_for_test(&mut session, &ctx);

    assert!(rec_dir.join("frame_00000.png").exists());
    assert!(rec_dir.join("frame_00001.png").exists());
    assert!(!rec_dir.join("frame_00002.png").exists());

    let toast = session
        .state
        .chrome
        .toasts
        .last()
        .expect("summary toast should be emitted");
    assert_eq!(toast.kind, ToastKind::Error);
    assert!(
        toast.text.contains('2') && toast.text.contains("1 dropped"),
        "expected toast with written=2 and dropped=1, got: {}",
        toast.text
    );
}

#[test]
fn flush_for_exit_drains_inflight_tail_frames_and_clears_ring_without_worker() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec_exit_tail");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    session.io.set_recording_max_frames_for_test(3);

    let frame = hive_gpu::CompletedFrame {
        width: 2,
        height: 2,
        pixels: [110u8, 160, 210, 255].repeat(4),
    };
    session
        .io
        .enqueue_captured_frames(&mut session.state, vec![frame.clone()], None);
    // Queue 3 tail frames in the ring; max_frames = 3 means only 2 tail frames should be written.
    session.io.push_test_ring_frame(frame.clone());
    session.io.push_test_ring_frame(frame.clone());
    session.io.push_test_ring_frame(frame.clone());

    session.io.flush_for_exit();
    assert_eq!(session.io.test_ring_len(), 0);
    assert!(rec_dir.join("frame_00000.png").exists());
    assert!(rec_dir.join("frame_00001.png").exists());
    assert!(rec_dir.join("frame_00002.png").exists());
    assert!(!rec_dir.join("frame_00003.png").exists());

    // When no recording worker is active, flush_for_exit still clears the ring.
    session.io.push_test_ring_frame(frame);
    assert_eq!(session.io.test_ring_len(), 1);
    session.io.flush_for_exit();
    assert_eq!(session.io.test_ring_len(), 0);
}
