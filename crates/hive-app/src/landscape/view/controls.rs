use super::{theme, tr, Action, FrameTarget, Page, Picker, Settings, UiLang};
use crate::ui::i18n::Msg;
use egui::{Button, DragValue, RichText, Ui};
use hive_analytics::landscape::{Axis, Region};

pub(super) fn rescale_region_axis(
    start: usize,
    end: usize,
    old_bins: usize,
    new_bins: usize,
) -> (usize, usize) {
    if old_bins == 0 || new_bins == 0 || old_bins == new_bins {
        return (
            start.min(new_bins.saturating_sub(1)),
            end.min(new_bins.saturating_sub(1)),
        );
    }
    let scale_lo = |idx: usize| -> usize {
        ((idx as f64 * new_bins as f64) / old_bins as f64)
            .floor()
            .clamp(0.0, (new_bins - 1) as f64) as usize
    };
    let scale_hi = |idx: usize| -> usize {
        (((idx + 1) as f64 * new_bins as f64) / old_bins as f64)
            .ceil()
            .clamp(1.0, new_bins as f64) as usize
            - 1
    };
    let new_start = scale_lo(start);
    let new_end = scale_hi(end);
    if start > end && new_start <= new_end + 1 {
        (0, new_bins - 1)
    } else {
        (new_start, new_end)
    }
}

pub(super) fn rescale_regions(s: &mut Settings, old_x: usize, old_y: usize) {
    if s.x.bins != old_x {
        for r in [&mut s.a, &mut s.b] {
            let (x0, x1) = rescale_region_axis(r.x_start, r.x_end, old_x, s.x.bins);
            r.x_start = x0;
            r.x_end = x1;
        }
    }
    if s.y.bins != old_y {
        for r in [&mut s.a, &mut s.b] {
            let (y0, y1) = rescale_region_axis(r.y_start, r.y_end, old_y, s.y.bins);
            r.y_start = y0;
            r.y_end = y1;
        }
    }
}

fn axis(ui: &mut Ui, l: UiLang, key: &str, a: &mut Axis, locked: bool) {
    let speed = (a.max - a.min).abs().clamp(1e-9, 1e9) / 500.;
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(key);
            let bins = ui
                .label(tr(l, "Bins", "分箱", "Classes", "Klassen", "Інтервали"))
                .id;
            ui.add(DragValue::new(&mut a.bins).range(2..=512))
                .labelled_by(bins);
            ui.add_enabled_ui(!locked, |ui| {
                ui.checkbox(
                    &mut a.periodic,
                    tr(l, "Periodic", "周期", "Périodique", "Periodisch", "Період."),
                );
            });
        });
        ui.horizontal_wrapped(|ui| {
            let lo = ui.label("Min").id;
            ui.add(DragValue::new(&mut a.min).speed(speed).max_decimals(10))
                .labelled_by(lo);
            let hi = ui.label("Max").id;
            ui.add(DragValue::new(&mut a.max).speed(speed).max_decimals(10))
                .labelled_by(hi);
        });
    });
}

fn interval(ui: &mut Ui, key: &str, lo: &mut usize, hi: &mut usize, n: usize) {
    let label = ui.label(key).id;
    ui.add(DragValue::new(lo).range(0..=n - 1))
        .labelled_by(label);
    let to = ui.label("→").id;
    ui.add(DragValue::new(hi).range(0..=n - 1)).labelled_by(to);
}

fn region(ui: &mut Ui, key: &str, r: &mut Region, nx: usize, ny: usize) {
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                if key == "A" {
                    theme::accent()
                } else {
                    theme::amber()
                },
                RichText::new(key).strong(),
            );
            interval(ui, "X", &mut r.x_start, &mut r.x_end, nx);
            interval(ui, "Y", &mut r.y_start, &mut r.y_end, ny);
        })
    });
}

fn sampling(ui: &mut Ui, l: UiLang, s: &mut Settings, times: &[f64], indexed: bool, locked: bool) {
    let n = times.len();
    ui.collapsing(
        tr(
            l,
            "Grid & sample range",
            "网格与采样区间",
            "Grille et sélection",
            "Gitter und Bereich",
            "Сітка та вибірка",
        ),
        |ui| {
            let old_x = s.x.bins;
            let old_y = s.y.bins;
            axis(ui, l, "X", &mut s.x, locked);
            axis(ui, l, "Y", &mut s.y, locked);
            rescale_regions(s, old_x, old_y);
            ui.horizontal_wrapped(|ui| {
                interval(
                    ui,
                    tr(
                        l,
                        "Rows · 0-based",
                        "行号 · 从 0 开始",
                        "Lignes depuis 0",
                        "Zeilen ab 0",
                        "Рядки від 0",
                    ),
                    &mut s.first,
                    &mut s.last,
                    n,
                );
            });
            if n >= 2 {
                let t0 = times[s.first.min(n - 1)];
                let t1 = times[s.last.min(n - 1)];
                let label = if indexed {
                    format!("{t0:.0} → {t1:.0}")
                } else {
                    format!("{t0:.2} → {t1:.2} ps")
                };
                ui.weak(format!(
                    "{}  {label}",
                    tr(l, "Time", "时间", "Temps", "Zeit", "Час")
                ));
            }
        },
    );
    ui.add_space(4.);
    ui.checkbox(
        &mut s.compare,
        tr(
            l,
            "Compare regions A and B",
            "比较 A、B 两个区域",
            "Comparer les régions A et B",
            "Gebiete A und B vergleichen",
            "Порівняти ділянки A і B",
        ),
    );
    if !s.compare {
        s.use_blocks = false;
        return;
    }
    ui.weak(tr(
        l,
        "Bin indices from 0. Reverse an interval to cross a periodic boundary.",
        "分箱从 0 开始。起始编号大于结束编号时跨越周期边界。",
        "Indices depuis 0. Inverser pour franchir une limite périodique.",
        "Indizes ab 0. Umgekehrte Bereiche überqueren die Periodengrenze.",
        "Індекси від 0. Зворотний інтервал перетинає періодичну межу.",
    ));
    region(ui, "A", &mut s.a, s.x.bins, s.y.bins);
    region(ui, "B", &mut s.b, s.x.bins, s.y.bins);
    bootstrap(ui, l, s);
}

fn bootstrap(ui: &mut Ui, l: UiLang, s: &mut Settings) {
    ui.add_space(4.);
    ui.checkbox(
        &mut s.use_blocks,
        tr(
            l,
            "95% interval for ΔF",
            "ΔF 的 95% 区间",
            "Intervalle à 95 % de ΔF",
            "95%-Intervall für ΔF",
            "95% інтервал ΔF",
        ),
    );
    if s.use_blocks {
        ui.horizontal_wrapped(|ui| {
            let id = ui
                .label(tr(
                    l,
                    "Draws",
                    "重采样次数",
                    "Tirages",
                    "Stichproben",
                    "Повтори",
                ))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.replicates).range(50..=1000))
                .labelled_by(id);
            let block = ui
                .label(tr(
                    l,
                    "Block length",
                    "块长",
                    "Taille de bloc",
                    "Blocklänge",
                    "Довжина блока",
                ))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.block_size).range(1..=250000))
                .labelled_by(block);
            let seed = ui
                .label(tr(l, "Seed", "种子", "Graine", "Startwert", "Зерно"))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.seed).range(0..=u32::MAX))
                .labelled_by(seed);
        });
    }
}

impl Page {
    fn data_controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            let demo = tr(
                l,
                "Coupled rotors",
                "双转子算例",
                "Rotors couplés",
                "Gekoppelte Rotoren",
                "Зв’язані ротори",
            );
            if ui
                .selectable_label(self.source.as_ref().is_some_and(|s| s.example), demo)
                .clicked()
            {
                self.load(ui.ctx(), None);
            }
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.open(ui.ctx(), Picker::Csv);
            }
        });
        if let Some(d) = &self.source {
            let source = if d.metadata["time_kind"] == "index" {
                tr(
                    l,
                    "Independent draws · no physical clock",
                    "独立平衡样本 · 无物理时间",
                    "Tirages indépendants sans temps physique",
                    "Unabhängig, keine physikalische Zeit",
                    "Незалежні вибірки без фізичного часу",
                )
            } else {
                d.metadata["source"].as_str().unwrap_or("CSV")
            };
            ui.weak(source);
            for key in ["x", "y"] {
                let a = &d.metadata[key];
                let raw = a["label"].as_str().unwrap_or(key);
                let label = if l == UiLang::Zh {
                    raw.replacen("Dihedral ", "二面角 ", 1)
                        .replacen("Angle ", "键角 ", 1)
                        .replacen("Distance ", "距离 ", 1)
                } else {
                    raw.to_string()
                };
                ui.label(format!(
                    "{}   {}  /  {}",
                    key.to_uppercase(),
                    label,
                    a["unit"].as_str().unwrap_or("1")
                ));
            }
        }
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            ui.monospace("frame,time_ps,x,y,weight");
            ui.label(tr(
                l,
                "Equilibrium frames only. Use 1 for equal weights.",
                "输入等间隔的平衡样本，等权时填 1。",
                "Équilibre uniquement. Poids égaux de 1.",
                "Gleichgewichtsdaten, Einheitsgewichte 1.",
                "Рівноважні кадри, рівні ваги 1.",
            ));
        });
        if ui
            .button(tr(
                l,
                "Extract from trajectory…",
                "从轨迹提取坐标…",
                "Extraire une trajectoire…",
                "Aus Trajektorie…",
                "Із траєкторії…",
            ))
            .clicked()
        {
            self.next = Some(Action::Import);
        }
    }

    fn settings(&mut self, ui: &mut Ui, l: UiLang) {
        let (Some(data), Some(s)) = (&self.source, &mut self.draft) else {
            return;
        };
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(5.);
        let initial = Settings::initial(data);
        let indexed = data.metadata["time_kind"] == "index";
        sampling(ui, l, s, &data.times, indexed, data.sidecar.is_some());
        ui.add_space(7.);
        let run = ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong())
                    .fill(theme::accent_dim()),
            )
            .clicked();
        if ui
            .small_button(tr(
                l,
                "Restore full grid",
                "恢复初始设置",
                "Réinitialiser",
                "Zurücksetzen",
                "Скинути",
            ))
            .clicked()
        {
            *s = initial;
        }
        if run {
            self.analyze(ui.ctx());
        }
    }

    fn export_controls(&mut self, ui: &mut Ui, l: UiLang, valid: bool) {
        let active = self.active.as_ref();
        let has_traj =
            active.is_some_and(|a| a.study.data.metadata["trajectory_sha256"].is_string());
        let frame_a = active.and_then(|a| a.study.regions.as_ref()?.frames.a);
        let frame_b = active.and_then(|a| a.study.regions.as_ref()?.frames.b);
        let cell_target = active.and_then(|a| {
            let (ix, iy) = self.chart.cursor()?;
            let frame = a.study.cell_representative(ix, iy)?;
            Some(FrameTarget::Cell { ix, iy, frame })
        });
        let btn = |ui: &mut Ui, enabled: bool, label: &str| {
            ui.add_enabled(enabled, Button::new(label)).clicked()
        };
        ui.horizontal_wrapped(|ui| {
            let ab = tr(
                l,
                "Export A/B…",
                "导出 A/B 构象…",
                "Exporter A/B…",
                "A/B exportieren…",
                "Експорт A/B…",
            );
            if btn(
                ui,
                valid && has_traj && frame_a.is_some() && frame_b.is_some(),
                ab,
            ) {
                self.next = Some(Action::Frames(FrameTarget::Pair));
            }
            let a_lbl = tr(l, "Export A…", "导出 A…", "Exporter A…", "A…", "Експорт A…");
            if btn(ui, valid && has_traj && frame_a.is_some(), a_lbl) {
                self.next = Some(Action::Frames(FrameTarget::RegionA));
            }
            let b_lbl = tr(l, "Export B…", "导出 B…", "Exporter B…", "B…", "Експорт B…");
            if btn(ui, valid && has_traj && frame_b.is_some(), b_lbl) {
                self.next = Some(Action::Frames(FrameTarget::RegionB));
            }
            let cell_lbl = tr(
                l,
                "Export cell…",
                "导出当前格…",
                "Cellule…",
                "Zelle…",
                "Клітинка…",
            );
            if btn(ui, valid && has_traj && cell_target.is_some(), cell_lbl) {
                if let Some(target) = cell_target {
                    self.next = Some(Action::Frames(target));
                }
            }
            let bench_lbl = tr(
                l,
                "Check rotors…",
                "转子解析验证…",
                "Vérifier les rotors…",
                "Rotoren prüfen…",
                "Перевірка роторів…",
            );
            if btn(ui, valid, bench_lbl) {
                self.next = Some(Action::Benchmark);
            }
        });
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| {
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.data_controls(ui, l);
            });
            ui.add_space(8.);
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.settings(ui, l);
            });
            ui.add_space(8.);
            let valid = self.profile().is_some();
            if ui
                .add_enabled(
                    valid,
                    Button::new(l.tr(Msg::EnergyExport))
                        .min_size(egui::vec2(ui.available_width(), 32.)),
                )
                .clicked()
            {
                self.open(ui.ctx(), Picker::Folder);
            }
            ui.add_space(5.);
            self.export_controls(ui, l, valid);
        });
        if let Some(path) = &self.saved {
            ui.colored_label(theme::emerald(), path.display().to_string());
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }
}
