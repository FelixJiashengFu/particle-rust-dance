//! Controls of canonical velocity rescaling and of FIRE minimization.

use egui::{Slider, SliderClamping, Ui};
use hive_core::{IntegratorMode, ThermostatMode};

use super::override_badge_and_reset;
use crate::app_state::{SimConfigState, UiChromeState};
use crate::ui::i18n::Msg;
use crate::ui::math::formula;

/// A search needs a limit above zero.
const FORCE_TOLERANCES: std::ops::RangeInclusive<f32> = 1e-5..=1.0;

/// A setting that is changed through its parameter path.
struct PathRow {
    path: &'static str,
    label: Msg,
    symbol: &'static str,
    range: std::ops::RangeInclusive<f32>,
}

impl PathRow {
    fn show(self, ui: &mut Ui, sim: &mut SimConfigState, chrome: &mut UiChromeState) -> bool {
        let lang = chrome.lang;
        let label = lang.tr(self.label);
        let mut changed = false;
        let overridden = sim.has_param_override(self.path);
        let label_id = ui
            .horizontal(|ui| {
                let id = ui.label(label).id;
                formula(ui, self.symbol);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    changed |= override_badge_and_reset(ui, lang, label, overridden, || {
                        sim.clear_param_override(self.path, chrome)
                    });
                });
                id
            })
            .inner;
        let mut value = sim.current_param_value(self.path, 0.0);
        let slider = Slider::new(&mut value, self.range)
            .logarithmic(true)
            .smallest_positive(1e-5)
            .clamping(SliderClamping::Never);
        if ui.add(slider).labelled_by(label_id).changed() {
            changed |= sim.set_param_override(self.path, value, chrome);
        }
        changed
    }
}

pub(super) fn ensemble_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let s = &sim.effective_config().simulation;
    let row = match (s.integrator, s.thermostat) {
        (IntegratorMode::VelocityVerlet, ThermostatMode::VelocityRescale) => PathRow {
            path: "simulation.thermostatTau",
            label: Msg::ThermostatTime,
            symbol: "τ_T",
            range: 0.01..=20.0,
        },
        // Zero is shown without a tolerance, but cannot be set as one.
        (IntegratorMode::Fire, _) => PathRow {
            path: "simulation.forceTolerance",
            label: Msg::ForceTolerance,
            symbol: r"F_{\mathrm{max}}",
            range: FORCE_TOLERANCES,
        },
        _ => return false,
    };
    row.show(ui, sim, chrome)
}

#[cfg(test)]
mod tests {
    use hive_core::{IntegratorMode, ThermostatMode};

    use super::super::show_params_tab;
    use super::FORCE_TOLERANCES;
    use crate::app_state::StudioState;
    use crate::ui::i18n::{integrator_label, thermostat_label, Msg, UiLang};

    fn labels(state: &mut StudioState) -> Vec<String> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(420.0, 2400.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_params_tab(ui, &mut state.sim, &mut state.chrome);
            });
        });
        out.textures_delta.clear();
        let update = out.platform_output.accesskit_update.expect("accesskit");
        update
            .nodes
            .iter()
            .filter_map(|(_, node)| node.value().or_else(|| node.label()).map(str::to_owned))
            .collect()
    }

    #[test]
    fn the_controls_follow_the_modes_in_every_language() {
        let yaml = hive_core::find_preset("06_stillinger_weber_3d")
            .unwrap()
            .yaml;
        for lang in UiLang::ALL {
            let mut state = StudioState::from_yaml(yaml, None, None, 1, lang).unwrap();
            let has = |shown: &[String], text: &str| shown.iter().any(|l| l == text);
            let shown = labels(&mut state);
            assert!(!has(&shown, lang.tr(Msg::ThermostatTime)));
            assert!(!has(&shown, lang.tr(Msg::ForceTolerance)));

            let StudioState { sim, chrome, .. } = &mut state;
            let rescale = |s: &mut hive_core::SimSettingsOverrides| {
                s.thermostat = Some(ThermostatMode::VelocityRescale);
            };
            assert!(sim.update_sim_overrides(rescale, chrome));
            assert!(sim.set_param_override("simulation.thermostatTau", 0.2, chrome));
            let shown = labels(&mut state);
            assert!(has(&shown, lang.tr(Msg::ThermostatTime)), "{shown:?}");
            let mode = thermostat_label(lang, ThermostatMode::VelocityRescale);
            assert!(has(&shown, mode), "{shown:?}");

            let StudioState { sim, chrome, .. } = &mut state;
            let search = |s: &mut hive_core::SimSettingsOverrides| {
                s.integrator = Some(IntegratorMode::Fire);
            };
            assert!(sim.update_sim_overrides(search, chrome));
            // Showing the row does not set a tolerance.
            assert!(!sim.has_param_override("simulation.forceTolerance"));
            let shown = labels(&mut state);
            assert!(has(&shown, lang.tr(Msg::ForceTolerance)), "{shown:?}");
            assert!(has(&shown, integrator_label(lang, IntegratorMode::Fire)));
            assert!(!state.sim.has_param_override("simulation.forceTolerance"));
        }
    }

    #[test]
    fn both_ends_of_the_tolerance_slider_are_accepted() {
        let yaml = include_str!("../../../../../tools/examples/fire-quench.yml");
        let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::ALL[0]).unwrap();
        for end in [FORCE_TOLERANCES.start(), FORCE_TOLERANCES.end()] {
            assert!(state.set_param_override("simulation.forceTolerance", *end));
        }
        assert!(!state.set_param_override("simulation.forceTolerance", 0.0));
    }
}
