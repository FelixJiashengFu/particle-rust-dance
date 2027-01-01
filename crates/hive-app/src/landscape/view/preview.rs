use hive_analytics::landscape::{Region, Surface};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RegionPreview {
    pub p_a: f64,
    pub p_b: f64,
    pub count_a: usize,
    pub count_b: usize,
    pub delta_f_kbt: Option<f64>,
    pub overlap: bool,
    pub valid: bool,
}

fn axis_valid(start: usize, end: usize, bins: usize, periodic: bool) -> bool {
    start < bins && end < bins && (start <= end || periodic)
}

/// Instant grid-level estimate of P(A), P(B), and ΔF = -ln(P_B / P_A) directly
/// from `Surface.cells`, used as an unapplied preview while dragging or editing regions.
pub(crate) fn grid_preview(surface: &Surface, a: Region, b: Region) -> RegionPreview {
    let valid = axis_valid(a.x_start, a.x_end, surface.x.bins, surface.x.periodic)
        && axis_valid(a.y_start, a.y_end, surface.y.bins, surface.y.periodic)
        && axis_valid(b.x_start, b.x_end, surface.x.bins, surface.x.periodic)
        && axis_valid(b.y_start, b.y_end, surface.y.bins, surface.y.periodic);
    if !valid {
        return RegionPreview {
            p_a: 0.0,
            p_b: 0.0,
            count_a: 0,
            count_b: 0,
            delta_f_kbt: None,
            overlap: false,
            valid: false,
        };
    }
    let mut p_a = 0.0;
    let mut p_b = 0.0;
    let mut count_a = 0usize;
    let mut count_b = 0usize;
    let mut overlap = false;
    let nx = surface.x.bins;
    for (k, cell) in surface.cells.iter().enumerate() {
        let i = k % nx;
        let j = k / nx;
        let in_a = a.contains(i, j);
        let in_b = b.contains(i, j);
        if in_a && in_b {
            overlap = true;
        }
        if in_a {
            p_a += cell.probability;
            count_a += cell.count;
        }
        if in_b {
            p_b += cell.probability;
            count_b += cell.count;
        }
    }
    let delta_f_kbt = if !overlap && p_a > 0.0 && p_b > 0.0 {
        Some(-(p_b / p_a).ln())
    } else {
        None
    };
    RegionPreview {
        p_a,
        p_b,
        count_a,
        count_b,
        delta_f_kbt,
        overlap,
        valid: true,
    }
}
