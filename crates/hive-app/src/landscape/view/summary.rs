use super::{preview::grid_preview, theme, Settings, Study, UiLang};
use crate::landscape::Regions;
use crate::ui::i18n::Msg;
use egui::{RichText, Ui};
use serde_json::Value;

fn live_preview(ui: &mut Ui, l: UiLang, study: &Study, draft: &Settings) {
    let p = grid_preview(&study.surface, draft.a, draft.b);
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(
            theme::amber(),
            RichText::new(l.tr(Msg::LandscapeLiveGridPreviewUnapplied)).strong(),
        );
    });
    if !p.valid {
        ui.colored_label(theme::amber(), l.tr(Msg::LandscapeRegionBoundsHint));
        return;
    }
    if p.overlap {
        ui.colored_label(theme::rose(), l.tr(Msg::LandscapeRegionsAAndBOverlap));
    }
    for (label, prob, count, color) in [
        ("A", p.p_a, p.count_a, theme::accent()),
        ("B", p.p_b, p.count_b, theme::amber()),
    ] {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(color, RichText::new(label).strong());
            ui.strong(format!("{:.3}%", 100. * prob));
            ui.weak(format!("N {count}"));
        });
    }
    ui.weak("ΔF = −ln(PB / PA) · kBT");
    if let Some(delta) = p.delta_f_kbt {
        ui.label(RichText::new(format!("{delta:+.4} kBT")).size(20.).strong());
    } else if !p.overlap {
        ui.colored_label(theme::amber(), l.tr(Msg::LandscapeInsufficientSupport));
    }
    ui.small(l.tr(Msg::LandscapePreviewHint));
}

fn metric(ui: &mut Ui, label: &str, value: impl ToString) {
    ui.horizontal_wrapped(|ui| {
        ui.weak(label);
        ui.strong(value.to_string());
    });
}

fn regions(ui: &mut Ui, l: UiLang, r: &Regions) {
    let c = r.comparison;
    ui.heading(l.tr(Msg::LandscapeRegionPopulations));
    for (label, p, frame, color) in [
        ("A", c.a, r.frames.a, theme::accent()),
        ("B", c.b, r.frames.b, theme::amber()),
    ] {
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(color, RichText::new(label).strong().size(17.));
            ui.strong(format!("{:.3}%", 100. * p.probability));
            ui.weak(format!("N {} · ESS {:.1}", p.count, p.kish_ess));
        });
        ui.add(
            egui::ProgressBar::new(p.probability as f32)
                .fill(color)
                .desired_height(5.),
        );
        if let Some(idx) = frame {
            ui.small(format!(
                "{}  {idx}",
                l.tr(Msg::LandscapeRepresentativeFrame)
            ));
        }
    }
    ui.add_space(10.);
    ui.weak("ΔF = −ln(PB / PA) · kBT");
    if let Some(delta) = c.delta_f_kbt {
        ui.label(RichText::new(format!("{delta:+.4} kBT")).size(23.).strong());
    } else {
        ui.colored_label(theme::amber(), l.tr(Msg::LandscapeInsufficientSupport));
    }
    if let Some(ci) = c.interval {
        let span = match (ci.lower_kbt, ci.upper_kbt) {
            (Some(lo), Some(hi)) => format!("[{lo:+.3}, {hi:+.3}] kBT"),
            _ => "—".to_string(),
        };
        metric(ui, "95%", span);
        ui.small(format!("{} / {} · bootstrap", ci.valid, ci.requested));
    }
}

fn sampling(ui: &mut Ui, l: UiLang, study: &Study) {
    let s = &study.surface;
    ui.heading(l.tr(Msg::LandscapeSampling));
    ui.add_space(5.);
    metric(ui, "N", s.count);
    metric(ui, "ESS", format!("{:.1}", s.kish_ess));
    metric(
        ui,
        l.tr(Msg::LandscapeOccupiedCells),
        format!("{} / {}", s.occupied_cells, s.cells.len()),
    );
    metric(ui, l.tr(Msg::LandscapeComponents), s.components);
    metric(
        ui,
        l.tr(Msg::LandscapeFirstVsLastHalfTv),
        s.split_tv.map_or("—".into(), |t| format!("{t:.4}")),
    );
    metric(
        ui,
        l.tr(Msg::LandscapeMassWithEss5),
        format!("{:.2}%", 100. * s.low_ess_mass),
    );
    metric(
        ui,
        l.tr(Msg::LandscapeLargestWeight),
        format!("{:.3}%", 100. * s.max_weight_fraction),
    );
    ui.small(l.tr(Msg::LandscapeWeightEssDoesNotCorrect));
    if s.components > 1
        || s.split_tv.is_none_or(|v| v > 0.2)
        || s.low_ess_mass > 0.05
        || s.max_weight_fraction > 0.1
    {
        ui.colored_label(
            theme::amber(),
            l.tr(Msg::LandscapeInspectCoverageWeightsAndStationarity),
        );
    }
}

fn benchmark_card(ui: &mut Ui, l: UiLang, study: &Study, doc: &Value) {
    let (label, colour) = if doc["passed"] == true {
        (l.tr(Msg::UmbrellaPassed), theme::emerald())
    } else {
        (l.tr(Msg::UmbrellaFailed), theme::rose())
    };
    ui.colored_label(
        colour,
        format!("{} · {}", l.tr(Msg::LandscapeRotors), label),
    );
    if let Some(tv) = doc["total_variation"].as_f64() {
        metric(ui, "TV", format!("{tv:.5}"));
    }
    if let Some(expected) = doc["regions"]["expected_delta_f_kbt"].as_f64() {
        metric(
            ui,
            l.tr(Msg::LandscapeExactDeltaF),
            format!("{expected:+.4} kBT"),
        );
        let ci = study
            .regions
            .as_ref()
            .and_then(|r| r.comparison.interval)
            .and_then(|v| v.lower_kbt.zip(v.upper_kbt));
        if ci.is_some_and(|(lo, hi)| expected < lo || expected > hi) {
            ui.colored_label(theme::amber(), l.tr(Msg::LandscapeExactDeltaFFallsOutside));
        }
    }
    if let Some(mass) = doc["expected_missing_mass"].as_f64() {
        metric(
            ui,
            l.tr(Msg::LandscapeMissingMass),
            format!("{:.3}%", 100. * mass),
        );
    }
}

pub(super) fn show(
    ui: &mut Ui,
    l: UiLang,
    study: &Study,
    draft: &Settings,
    applied: bool,
    same_axes: bool,
    check: Option<&Value>,
) {
    let show_preview = draft.compare
        && same_axes
        && (!applied
            || study
                .regions
                .as_ref()
                .is_none_or(|r| r.a != draft.a || r.b != draft.b));
    if show_preview {
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            live_preview(ui, l, study, draft);
        });
        ui.add_space(8.);
    }
    if let Some(r) = &study.regions {
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if !applied {
                ui.weak(l.tr(Msg::LandscapeLastAppliedResult));
            }
            regions(ui, l, r);
        });
        ui.add_space(8.);
    }
    if let Some(doc) = check {
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            benchmark_card(ui, l, study, doc);
        });
        ui.add_space(8.);
    }
    theme::card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        sampling(ui, l, study);
    });
}
