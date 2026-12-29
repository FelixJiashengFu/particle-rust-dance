use super::{display, num, rows, theme, Bin, Ui, UiLang, Value};
use crate::ui::i18n::Msg;

pub(super) fn bootstrap(ui: &mut Ui, l: UiLang, profile: &Value, bins: &[Bin]) {
    let bs = &profile["bootstrap"];
    let Some(i) = bs["reference_bin"].as_u64() else {
        return;
    };
    let fixed = l.tr(Msg::UmbrellaFixedReference);
    let blocks = l.tr(Msg::UmbrellaBlockSize);
    let used = l.tr(Msg::UmbrellaUsableDraws);
    let x = display(bins.get(i as usize).map(|b| b.center));
    ui.weak(format!(
        "95% bootstrap   ·   {blocks} {}   ·   {used} {} / {}   ·   {fixed} CV {x}",
        bs["block_size"], bs["solved_with_reference"], bs["requested"]
    ));
}

fn warning(l: UiLang, id: &str) -> &'static str {
    match id {
        "weak_peak_support" => l.tr(Msg::UmbrellaAMinimumReliesOn20),
        "low_adjacent_overlap" => l.tr(Msg::UmbrellaAdjacentOverlapBelow010),
        "internal_sampling_gap" => l.tr(Msg::UmbrellaUnsampledBinsInsideTheProfile),
        "incomplete_bootstrap" => l.tr(Msg::UmbrellaSomeReplicatesFailedOrMissed),
        "missing_intervals" => l.tr(Msg::UmbrellaIntervalsOmittedWhereFewerThan),
        "probability_underflow" => l.tr(Msg::UmbrellaSomeProbabilitiesRoundedToZero),
        _ => l.tr(Msg::UmbrellaReviewProfileJson),
    }
}

pub(super) fn warnings(ui: &mut Ui, l: UiLang, profile: &Value) {
    for id in rows(&profile["warnings"]).iter().filter_map(Value::as_str) {
        ui.colored_label(theme::amber(), warning(l, id));
    }
}

fn status(ui: &mut Ui, l: UiLang, pass: &Value) {
    let (name, fg, bg) = match pass.as_bool() {
        Some(true) => (
            l.tr(Msg::UmbrellaPassed),
            theme::emerald(),
            theme::emerald_dim(),
        ),
        Some(false) => (l.tr(Msg::UmbrellaFailed), theme::rose(), theme::rose_dim()),
        None => (
            l.tr(Msg::UmbrellaNoLimits),
            theme::text_primary(),
            theme::wash(16),
        ),
    };
    theme::pill_badge(ui, name, fg, bg);
}

fn measured(ui: &mut Ui, name: &str, value: &Value, limit: &Value) {
    let unit = if name == "TV" { "" } else { " kBT" };
    let threshold = if limit.is_number() {
        format!(" / {}", display(num(limit)))
    } else {
        String::new()
    };
    ui.monospace(format!("{name}  {}{threshold}{unit}", display(num(value))));
}

pub(super) fn mbar(ui: &mut Ui, l: UiLang, mb: &Value) {
    let check = &mb["comparison"];
    ui.add_space(6.);
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(theme::plot_series(1), "PyMBAR");
        if check.is_object() {
            status(ui, l, &check["passed"]);
            measured(ui, "RMSE", &check["rmse_kbt"], &check["max_rmse_kbt"]);
            measured(ui, "TV", &check["total_variation"], &check["max_tv"]);
        }
        let gap = l.tr(Msg::UmbrellaOverlapGap);
        ui.label(format!(
            "{gap}   {}",
            display(num(&mb["overlap"]["spectral_gap"]))
        ));
    });
    let support = &check["supported"];
    if support.is_object() {
        let shifted = l.tr(Msg::UmbrellaAlignedRmse);
        ui.weak(format!(
            "Kish ESS ≥ {}    ·    {} / {}    ·    {shifted}  {} kBT",
            support["min_kish_ess"],
            support["bins"],
            check["occupied_bins"],
            display(num(&support["shifted_rmse_kbt"]))
        ));
    }
    if rows(&mb["bins"]).iter().any(|b| {
        num(&b["free_energy_kbt"]) == Some(0.) && num(&b["kish_ess"]).is_some_and(|e| e < 20.)
    }) {
        ui.colored_label(theme::amber(), l.tr(Msg::UmbrellaPymbarMinimumHasKishEss));
    }
}

pub(super) fn analytic(ui: &mut Ui, l: UiLang, reference: &Value) {
    ui.add_space(6.);
    let title = l.tr(Msg::UmbrellaAnalyticCoreBins);
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(theme::plot_series(2), title);
        status(ui, l, &reference["passed"]);
        let region = &reference["region_nm"];
        ui.label(format!(
            "{} … {} nm   ·   {} / {}",
            display(num(&region[0])),
            display(num(&region[1])),
            reference["supported_bins"],
            reference["core_bins"]
        ));
        measured(
            ui,
            "RMSE",
            &reference["rmse_kbt"],
            &reference["max_rmse_kbt"],
        );
    });
    let barrier = &reference["barrier"];
    if barrier.is_object() {
        let name = l.tr(Msg::UmbrellaBarrierMeasuredAnalytic);
        ui.label(format!(
            "{name}    {} / {} kBT",
            display(num(&barrier["observed_kbt"])),
            display(num(&barrier["reference_kbt"]))
        ));
    }
}
