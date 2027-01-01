use hive_analytics::landscape::Surface;

/// A single iso-energy contour segment in normalized `[0, 1]^2` grid coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContourSegment {
    pub a: [f32; 2],
    pub b: [f32; 2],
}

fn interp(p0: [f32; 2], p1: [f32; 2], v0: f64, v1: f64, level: f64) -> [f32; 2] {
    let denom = v1 - v0;
    let t = if denom.abs() < 1e-12 {
        0.5
    } else {
        ((level - v0) / denom).clamp(0.0, 1.0) as f32
    };
    [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]
}

fn emit_cell_contours(
    out: &mut Vec<ContourSegment>,
    pts: [[f32; 2]; 4],
    vals: [f64; 4],
    level: f64,
) {
    let [p00, p10, p11, p01] = pts;
    let [f00, f10, f11, f01] = vals;
    let mask = (usize::from(f00 >= level))
        | (usize::from(f10 >= level) << 1)
        | (usize::from(f11 >= level) << 2)
        | (usize::from(f01 >= level) << 3);
    let edge_pt = |e: usize| match e {
        0 => interp(p00, p10, f00, f10, level),
        1 => interp(p10, p11, f10, f11, level),
        2 => interp(p11, p01, f11, f01, level),
        _ => interp(p01, p00, f01, f00, level),
    };
    let mut push = |e0: usize, e1: usize| {
        out.push(ContourSegment {
            a: edge_pt(e0),
            b: edge_pt(e1),
        });
    };
    match mask {
        0 | 15 => {}
        1 | 14 => push(3, 0),
        2 | 13 => push(0, 1),
        3 | 12 => push(3, 1),
        4 | 11 => push(1, 2),
        6 | 9 => push(0, 2),
        7 | 8 => push(2, 3),
        5 => {
            if 0.25 * (f00 + f10 + f11 + f01) >= level {
                push(3, 2);
                push(0, 1);
            } else {
                push(3, 0);
                push(1, 2);
            }
        }
        10 => {
            if 0.25 * (f00 + f10 + f11 + f01) >= level {
                push(3, 0);
                push(1, 2);
            } else {
                push(3, 2);
                push(0, 1);
            }
        }
        _ => {}
    }
}

/// Extract iso-energy contour segments using marching squares over cell centers.
/// Only dual cells where all four corners have finite `free_energy_kbt` emit segments.
pub(crate) fn compute_contours(
    s: &Surface,
    max_energy: f64,
    num_levels: usize,
) -> Vec<ContourSegment> {
    if num_levels == 0
        || !max_energy.is_finite()
        || max_energy <= 0.0
        || s.x.bins < 2
        || s.y.bins < 2
    {
        return Vec::new();
    }
    let nx = s.x.bins;
    let ny = s.y.bins;
    let inv_nx = 1.0 / nx as f32;
    let inv_ny = 1.0 / ny as f32;
    let step = max_energy / (num_levels + 1) as f64;
    let levels: Vec<f64> = (1..=num_levels).map(|k| step * k as f64).collect();
    let mut out = Vec::new();

    for j in 0..ny - 1 {
        let v_bot = (j as f32 + 0.5) * inv_ny;
        let v_top = (j as f32 + 1.5) * inv_ny;
        let row0 = j * nx;
        let row1 = (j + 1) * nx;
        for i in 0..nx - 1 {
            let (Some(f00), Some(f10), Some(f11), Some(f01)) = (
                s.cells[row0 + i].free_energy_kbt,
                s.cells[row0 + i + 1].free_energy_kbt,
                s.cells[row1 + i + 1].free_energy_kbt,
                s.cells[row1 + i].free_energy_kbt,
            ) else {
                continue;
            };
            let lo = f00.min(f10).min(f11).min(f01);
            let hi = f00.max(f10).max(f11).max(f01);
            if hi <= levels[0] || lo >= *levels.last().unwrap() {
                continue;
            }
            let u_left = (i as f32 + 0.5) * inv_nx;
            let u_right = (i as f32 + 1.5) * inv_nx;
            let pts = [
                [u_left, v_bot],
                [u_right, v_bot],
                [u_right, v_top],
                [u_left, v_top],
            ];
            let vals = [f00, f10, f11, f01];
            for &level in &levels {
                if level > lo && level < hi {
                    emit_cell_contours(&mut out, pts, vals, level);
                }
            }
        }
    }
    out
}
