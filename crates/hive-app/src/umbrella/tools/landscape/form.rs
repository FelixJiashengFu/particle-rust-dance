use super::{integer, FrameTarget, Surface, Ui, UiLang};
use crate::ui::i18n::Msg;
use std::process::Command;

pub(super) fn append_frame_target(cmd: &mut Command, target: FrameTarget) {
    match target {
        FrameTarget::Pair => {}
        FrameTarget::RegionA => {
            cmd.args(["--target", "a"]);
        }
        FrameTarget::RegionB => {
            cmd.args(["--target", "b"]);
        }
        FrameTarget::Cell { ix, iy, frame } => {
            cmd.args([
                "--target",
                "cell",
                "--cell-x",
                &ix.to_string(),
                "--cell-y",
                &iy.to_string(),
                "--cell-frame",
                &frame.to_string(),
            ]);
        }
    }
}

pub(super) fn frames_target_ui(ui: &mut Ui, l: UiLang, s: &mut Surface) {
    ui.label(l.tr(Msg::UmbrellaSourceFilesHint));
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut s.frame_target, FrameTarget::Pair, "A + B");
        ui.selectable_value(&mut s.frame_target, FrameTarget::RegionA, "A");
        ui.selectable_value(&mut s.frame_target, FrameTarget::RegionB, "B");
        if let FrameTarget::Cell { ix, iy, frame } = s.frame_target {
            ui.strong(format!("[{ix}, {iy}] · #{frame}"));
        }
    });
    ui.weak("PDB  +  XYZ  +  frames.json");
}

pub(super) fn coverage(ui: &mut Ui, l: UiLang, s: &mut Surface) {
    ui.label(l.tr(Msg::UmbrellaRunIndependentRotorEnsemblesCount));
    integer(
        ui,
        l.tr(Msg::UmbrellaIndependentSeeds),
        &mut s.seeds,
        1,
        100,
    );
    integer(
        ui,
        l.tr(Msg::UmbrellaFramesPerSeed),
        &mut s.study_frames,
        1000,
        200000,
    );
    integer(
        ui,
        l.tr(Msg::UmbrellaBootstrapReplicates),
        &mut s.bootstrap,
        50,
        1000,
    );
    ui.weak("coverage.json  +  seeds.csv  +  protocol.json");
}
