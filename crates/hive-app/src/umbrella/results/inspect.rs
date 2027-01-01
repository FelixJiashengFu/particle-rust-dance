//! Cursor readout, reference comparison, and baseline delta display for WHAM results.
use super::{baseline::Baseline, display, theme, tr, Bin, Results, Ui, UiLang};
use egui::RichText;

impl Results {
    pub(super) fn inspect(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        bins: &[Bin],
        baseline: Option<&Baseline>,
        unit: &str,
    ) {
        let name = tr(l, "Bin", "分箱", "Classe", "Intervall", "Інтервал");
        ui.horizontal(|ui| {
            let label = ui.label(name);
            let mut position = self.cursor + 1;
            ui.spacing_mut().slider_width = (ui.available_width() - 96.).clamp(70., 460.);
            ui.add(egui::Slider::new(&mut position, 1..=bins.len()).integer())
                .labelled_by(label.id);
            self.cursor = position.saturating_sub(1).min(bins.len() - 1);
        });
        let b = bins[self.cursor];
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("CV   {} {unit}", display(Some(b.center))));
            if b.count == 0 {
                ui.weak(tr(
                    l,
                    "Unsampled",
                    "未采样",
                    "Non échantillonné",
                    "Keine Daten",
                    "Немає даних",
                ));
                return;
            }
            ui.colored_label(
                theme::plot_series(0),
                RichText::new(format!("F   {} kBT", display(b.energy))).strong(),
            );
            ui.monospace(format!("P  {}", display(b.probability)));
            ui.monospace(format!("N  {}", b.count));
            let windows = tr(l, "Windows", "窗口", "Fenêtres", "Fenster", "Вікна");
            ui.label(format!("{windows}  {}", b.windows));
            if let Some((lo, hi)) = b.interval {
                ui.monospace(format!(
                    "95%  [{} … {}] kBT",
                    display(Some(lo)),
                    display(Some(hi))
                ));
            }
        });
        self.comparison(ui, l, bins, unit);
        self.overlay_readout(ui, l, b, baseline);
    }

    fn overlay_readout(&self, ui: &mut Ui, l: UiLang, b: Bin, baseline: Option<&Baseline>) {
        let base_val = baseline
            .filter(|_| self.show_baseline)
            .and_then(|base| base.value_at(b.center, self.probability).map(|v| (base, v)));
        if b.mbar.is_none() && b.analytic.is_none() && base_val.is_none() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if let Some((base, bv)) = base_val {
                let val = if self.probability {
                    display(Some(bv))
                } else {
                    format!("{} kBT", display(Some(bv)))
                };
                ui.colored_label(theme::plot_series(3), format!("{}  {val}", base.label));
                if let (false, Some(f)) = (self.probability, b.energy) {
                    let cur = tr(l, "Current", "当前", "Actuel", "Aktuell", "Поточна");
                    ui.monospace(format!(
                        "{cur} − {}   {} kBT",
                        base.label,
                        display(Some(f - bv))
                    ));
                }
            }
            if b.mbar.is_some() {
                let val = if self.probability {
                    display(b.mbar_probability)
                } else {
                    format!("{} kBT", display(b.mbar))
                };
                ui.colored_label(theme::plot_series(1), format!("PyMBAR  {val}"));
                let c = if b.ess.is_some_and(|e| e < 20.) {
                    theme::amber()
                } else {
                    theme::text_secondary()
                };
                ui.colored_label(c, format!("Kish ESS   {}", display(b.ess)));
            }
            if let Some((f, r)) = b.energy.zip(b.analytic) {
                let reference = tr(
                    l,
                    "Analytic",
                    "解析参考",
                    "Analytique",
                    "Analytisch",
                    "Аналітично",
                );
                ui.colored_label(
                    theme::plot_series(2),
                    format!("{reference}  {} kBT", display(Some(r))),
                );
                ui.monospace(format!("WHAM − {reference}   {} kBT", display(Some(f - r))));
            }
        });
    }

    fn comparison(&mut self, ui: &mut Ui, l: UiLang, bins: &[Bin], unit: &str) {
        let b = bins[self.cursor];
        ui.horizontal_wrapped(|ui| {
            let use_here = tr(
                l,
                "Set reference",
                "设为基准",
                "Définir la référence",
                "Als Referenz",
                "Задати опору",
            );
            if ui
                .add_enabled(b.count > 0, egui::Button::new(use_here))
                .clicked()
            {
                self.anchor = Some(self.cursor);
            }
            let Some(i) = self.anchor else { return };
            let a = bins[i];
            let name = tr(l, "Reference", "基准", "Référence", "Referenz", "Опора");
            let text = format!("{name}   {} {unit}", display(Some(a.center)));
            if ui.button(text).clicked() {
                self.cursor = i;
            }
            let delta = b.energy.zip(a.energy).map(|(f, f0)| f - f0);
            ui.colored_label(
                theme::accent(),
                RichText::new(format!("ΔF   {} kBT", display(delta))).strong(),
            );
        });
    }
}
