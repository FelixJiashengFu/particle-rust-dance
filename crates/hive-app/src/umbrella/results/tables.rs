//! Scrollable, sortable, filterable full bin table and summary metrics.
use super::{
    display, num, rows, tr, window_table, Bin, Results, ResultsAction, ResultsInput, Ui, UiLang,
};

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum BinFilter {
    #[default]
    All,
    Flagged,
    Unsampled,
    SingleWindow,
    MissingCi,
    LowEss,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BinSortCol {
    Center,
    Count,
    Windows,
    Energy,
    Probability,
    Ess,
}

#[derive(Clone, Copy)]
pub(super) struct TableState {
    pub bin_filter: BinFilter,
    pub bin_sort: (BinSortCol, bool),
    pub windows: window_table::WindowTableState,
}

impl Default for TableState {
    fn default() -> Self {
        Self {
            bin_filter: BinFilter::All,
            bin_sort: (BinSortCol::Center, true),
            windows: window_table::WindowTableState::default(),
        }
    }
}

pub(super) fn matches_filter(b: &Bin, filter: BinFilter, has_ci: bool, has_mbar: bool) -> bool {
    let unsampled = b.count == 0;
    let single = b.count > 0 && b.windows <= 1;
    let missing_ci = has_ci && b.count > 0 && b.interval.is_none();
    let low_ess = has_mbar && b.ess.is_some_and(|e| e < 20.0);
    match filter {
        BinFilter::All => true,
        BinFilter::Flagged => unsampled || single || missing_ci || low_ess,
        BinFilter::Unsampled => unsampled,
        BinFilter::SingleWindow => single,
        BinFilter::MissingCi => missing_ci,
        BinFilter::LowEss => low_ess,
    }
}

fn cmp_opt(a: Option<f64>, b: Option<f64>) -> std::cmp::Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
}

pub(super) fn filtered_sorted_bins(
    bins: &[Bin],
    filter: BinFilter,
    (col, asc): (BinSortCol, bool),
    has_ci: bool,
    has_mbar: bool,
) -> Vec<usize> {
    let mut indices: Vec<usize> = bins
        .iter()
        .enumerate()
        .filter(|(_, b)| matches_filter(b, filter, has_ci, has_mbar))
        .map(|(i, _)| i)
        .collect();
    indices.sort_by(|&ia, &ib| {
        let (a, b) = (&bins[ia], &bins[ib]);
        let ord = match col {
            BinSortCol::Center => a.center.total_cmp(&b.center),
            BinSortCol::Count => a.count.cmp(&b.count),
            BinSortCol::Windows => a.windows.cmp(&b.windows),
            BinSortCol::Energy => cmp_opt(a.energy, b.energy),
            BinSortCol::Probability => cmp_opt(a.probability, b.probability),
            BinSortCol::Ess => cmp_opt(a.ess, b.ess),
        };
        if asc {
            ord
        } else {
            ord.reverse()
        }
    });
    indices
}

fn filter_chips(
    ui: &mut Ui,
    l: UiLang,
    bins: &[Bin],
    state: &mut BinFilter,
    has_ci: bool,
    has_mbar: bool,
) {
    let chips = [
        (
            BinFilter::All,
            tr(l, "All", "全部", "Toutes", "Alle", "Усі"),
            true,
        ),
        (
            BinFilter::Flagged,
            tr(
                l,
                "Flagged",
                "异常标记",
                "Signalées",
                "Markiert",
                "Позначені",
            ),
            true,
        ),
        (
            BinFilter::Unsampled,
            tr(
                l,
                "Unsampled",
                "未采样",
                "Non échantillonnées",
                "Unbelegt",
                "Незаповнені",
            ),
            true,
        ),
        (
            BinFilter::SingleWindow,
            tr(
                l,
                "Single window",
                "单窗口",
                "1 fenêtre",
                "1 Fenster",
                "1 вікно",
            ),
            true,
        ),
        (
            BinFilter::MissingCi,
            tr(
                l,
                "Missing 95%",
                "缺 95% 区间",
                "Sans IC 95 %",
                "Ohne 95 %",
                "Без 95 %",
            ),
            has_ci,
        ),
        (BinFilter::LowEss, "ESS < 20", has_mbar),
    ];
    ui.horizontal_wrapped(|ui| {
        for (filter, label, visible) in chips {
            if !visible {
                continue;
            }
            let n = bins
                .iter()
                .filter(|b| matches_filter(b, filter, has_ci, has_mbar))
                .count();
            ui.selectable_value(state, filter, format!("{label} ({n})"));
        }
    });
}

fn sort_btn(ui: &mut Ui, width: f32, label: &str, col: BinSortCol, sort: &mut (BinSortCol, bool)) {
    let text = if sort.0 == col {
        format!("{label} {}", if sort.1 { "▲" } else { "▼" })
    } else {
        label.to_owned()
    };
    let resp = ui.add_sized([width, 20.], egui::Button::selectable(sort.0 == col, text));
    if resp.clicked() {
        if sort.0 == col {
            sort.1 = !sort.1;
        } else {
            *sort = (col, true);
        }
    }
}

const BIN_COL_W: [f32; 8] = [84., 62., 62., 82., 82., 126., 86., 76.];

fn mono_cell(ui: &mut Ui, width: f32, height: f32, text: impl Into<String>) {
    ui.add_sized(
        [width, height],
        egui::Label::new(egui::RichText::new(text.into()).monospace()),
    );
}

fn bin_row(ui: &mut Ui, i: usize, b: &Bin, row_h: f32, results: &mut Results, domain: (f64, f64)) {
    let h = row_h - 2.;
    ui.horizontal(|ui| {
        if ui
            .add_sized(
                [BIN_COL_W[0], h],
                egui::Button::selectable(i == results.cursor, display(Some(b.center))),
            )
            .clicked()
        {
            results.cursor = i;
            results.ensure_cv_visible(b.center, domain);
        }
        mono_cell(ui, BIN_COL_W[1], h, b.count.to_string());
        mono_cell(ui, BIN_COL_W[2], h, b.windows.to_string());
        mono_cell(ui, BIN_COL_W[3], h, display(b.probability));
        mono_cell(ui, BIN_COL_W[4], h, display(b.energy));
        let ci_str = b
            .interval
            .map(|(lo, hi)| format!("{} … {}", display(Some(lo)), display(Some(hi))))
            .unwrap_or_else(|| "—".into());
        mono_cell(ui, BIN_COL_W[5], h, ci_str);
        mono_cell(ui, BIN_COL_W[6], h, display(b.mbar));
        mono_cell(ui, BIN_COL_W[7], h, display(b.ess));
    });
}

fn bin_table_rows(
    ui: &mut Ui,
    l: UiLang,
    bins: &[Bin],
    indices: &[usize],
    results: &mut Results,
    domain: (f64, f64),
) {
    let win_hdr = tr(l, "Win", "窗口", "Fen.", "Fen.", "Вік.");
    egui::ScrollArea::horizontal()
        .id_salt("wham-bins-h")
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                sort_btn(
                    ui,
                    BIN_COL_W[0],
                    "CV",
                    BinSortCol::Center,
                    &mut results.table.bin_sort,
                );
                sort_btn(
                    ui,
                    BIN_COL_W[1],
                    "N",
                    BinSortCol::Count,
                    &mut results.table.bin_sort,
                );
                sort_btn(
                    ui,
                    BIN_COL_W[2],
                    win_hdr,
                    BinSortCol::Windows,
                    &mut results.table.bin_sort,
                );
                sort_btn(
                    ui,
                    BIN_COL_W[3],
                    "P",
                    BinSortCol::Probability,
                    &mut results.table.bin_sort,
                );
                sort_btn(
                    ui,
                    BIN_COL_W[4],
                    "F / kBT",
                    BinSortCol::Energy,
                    &mut results.table.bin_sort,
                );
                ui.add_sized(
                    [BIN_COL_W[5], 20.],
                    egui::Label::new(egui::RichText::new("95% / kBT").strong()),
                );
                ui.add_sized(
                    [BIN_COL_W[6], 20.],
                    egui::Label::new(egui::RichText::new("PyMBAR").strong()),
                );
                sort_btn(
                    ui,
                    BIN_COL_W[7],
                    "Kish ESS",
                    BinSortCol::Ess,
                    &mut results.table.bin_sort,
                );
            });
            ui.separator();
            let row_h = 22.0;
            egui::ScrollArea::vertical()
                .id_salt("wham-bins-v")
                .max_height(240.)
                .auto_shrink([false, true])
                .show_rows(ui, row_h, indices.len(), |ui, range| {
                    for &i in &indices[range] {
                        bin_row(ui, i, &bins[i], row_h, results, domain);
                    }
                });
        });
}

pub(super) fn show(
    ui: &mut Ui,
    l: UiLang,
    input: &ResultsInput<'_>,
    bins: &[Bin],
    results: &mut Results,
    action: &mut ResultsAction,
) {
    let profile = input.profile;
    let windows = rows(&profile["windows"]);
    let occupied = bins.iter().filter(|b| b.count > 0).count();
    let total = bins.iter().map(|b| b.count).sum::<u64>();
    let coverage = tr(
        l,
        "Occupied bins",
        "已采样分箱",
        "Classes occupées",
        "Belegte Intervalle",
        "Заповнені інтервали",
    );
    let residual = tr(l, "Residual", "残差", "Résidu", "Residuum", "Залишок");
    ui.add_space(6.);
    ui.horizontal_wrapped(|ui| {
        ui.weak(format!(
            "{coverage}   {occupied} / {}   ·   N  {total}",
            bins.len()
        ));
        ui.weak(format!(
            "WHAM   {}   ·   {residual}  {}",
            profile["iterations"],
            display(num(&profile["residual"]))
        ));
    });
    let has_ci = profile["bootstrap"].is_object();
    let has_mbar = input.mbar.is_some();
    let indices = filtered_sorted_bins(
        bins,
        results.table.bin_filter,
        results.table.bin_sort,
        has_ci,
        has_mbar,
    );
    let bins_title = tr(l, "Bins", "分箱表", "Classes", "Intervalle", "Інтервали");
    let domain = (
        num(&profile["min"]).unwrap_or(0.0),
        num(&profile["max"]).unwrap_or(1.0),
    );
    ui.collapsing(
        format!("{bins_title}   ·   {} / {}", indices.len(), bins.len()),
        |ui| {
            filter_chips(ui, l, bins, &mut results.table.bin_filter, has_ci, has_mbar);
            ui.add_space(4.);
            bin_table_rows(ui, l, bins, &indices, results, domain);
        },
    );
    let title = tr(
        l,
        "Window overlap",
        "窗口重叠度",
        "Recouvrement",
        "Fensterüberlappung",
        "Перекриття вікон",
    );
    let total_windows = input.all_windows.len().max(windows.len());
    let win_header = if total_windows > windows.len() {
        format!("{title}   ·   {} / {total_windows}", windows.len())
    } else {
        format!("{title}   ·   {}", windows.len())
    };
    egui::CollapsingHeader::new(win_header)
        .default_open(true)
        .show(ui, |ui| window_table::show(ui, l, input, results, action));
}
