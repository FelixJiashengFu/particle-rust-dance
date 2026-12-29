use super::{integer, tr, FrameTarget, Surface, Ui, UiLang};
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
    ui.label(tr(
        l,
        "Use the original files for the current 2D profile.",
        "使用当前二维结果对应的原始文件。",
        "Utilisez les fichiers d’origine du profil 2D.",
        "Originaldateien für das aktuelle 2D-Profil nutzen.",
        "Використайте вихідні файли для поточного 2D-профілю.",
    ));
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
    ui.label(tr(
        l,
        "Run independent rotor ensembles. Count how often the 95% bootstrap interval contains the known ΔF.",
        "独立抽取多组转子构型，统计 95% 自助法置信区间覆盖理论 ΔF 的次数。",
        "Simuler des ensembles de rotors indépendants. Compter les intervalles bootstrap à 95 % contenant le ΔF théorique.",
        "Unabhängige Rotorstichproben erzeugen. Wie oft liegt das bekannte ΔF im 95-%-Bootstrap-Intervall?",
        "Згенерувати незалежні ансамблі роторів і підрахувати 95% бутстреп-інтервали, що містять теоретичну ΔF.",
    ));
    integer(
        ui,
        tr(
            l,
            "Independent seeds",
            "独立种子数",
            "Graines indépendantes",
            "Unabhängige Startwerte",
            "Незалежні зерна",
        ),
        &mut s.seeds,
        1,
        100,
    );
    integer(
        ui,
        tr(
            l,
            "Frames per seed",
            "每个种子的构型数",
            "Images par graine",
            "Bilder je Lauf",
            "Кадрів на запуск",
        ),
        &mut s.study_frames,
        1000,
        200000,
    );
    integer(
        ui,
        tr(
            l,
            "Bootstrap replicates",
            "自助重采样次数",
            "Réplications bootstrap",
            "Bootstrap-Wiederholungen",
            "Бутстреп-повтори",
        ),
        &mut s.bootstrap,
        50,
        1000,
    );
    ui.weak("coverage.json  +  seeds.csv  +  protocol.json");
}
