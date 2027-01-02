//! Four independent neighbors of one particle in a monatomic shifted LJ fluid.
//! Do not reduce horizontally. Scatter in the original order so the next step
//! sees the same rounded forces, per-particle energies and virial.
use super::*;
use crate::gpu_types::PAIR_LENNARD_JONES;
use crate::potentials::{shifted_force_lj_with_cut, R_SAFE_MIN, SIGMA_RATIO_MAX};
use glam::Vec4;

// Compile-time vectors. LLVM turns `Vec4::splat(literal)` inside the kernels into a call that fills
// memory, which took a fifth of the time of a step on Apple silicon.
const SMALLEST_R: Vec4 = Vec4::splat(R_SAFE_MIN);
const LARGEST_RATIO: Vec4 = Vec4::splat(SIGMA_RATIO_MAX);
/// Pairs closer than the square root of this count as one point without a direction.
pub(super) const COINCIDENT_SQ: Vec4 = Vec4::splat(1e-10);

#[inline]
pub(super) fn eligible(bufs: ForceBuffers<'_>) -> bool {
    bufs.pair_table.len() == 1
        && bufs.pair_table[0].meta[3] == 0
        && bufs.pair_table[0].meta[0] == PAIR_LENNARD_JONES
        && bufs.pair_table[0].harm_gauss[2] > 0.0
}

/// Same operations and guards as `shifted_force_lj_with_cut`. The caller
/// masks out inactive lanes and applies the direction using the actual r.
#[inline(always)]
pub(super) fn shifted_four(
    r: Vec4,
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
) -> (Vec4, Vec4) {
    let [sigma, eps, _, _] = entry.lj_wca;
    let rc = entry.harm_gauss[2];
    let inv = Vec4::ONE / r.max(SMALLEST_R);
    let sr = (inv * sigma).min(LARGEST_RATIO);
    let sr2 = sr * sr;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    let energy =
        (sr12 - sr6) * (4.0 * eps) - Vec4::splat(cache.lj_vc) + (r - Vec4::splat(rc)) * cache.lj_fc;
    let force = ((sr12 * 2.0 - sr6) * (24.0 * eps)) * inv - Vec4::splat(cache.lj_fc);
    (energy, force)
}

pub(super) fn accumulate(
    i: usize,
    pos: Vec3,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    acc: &mut PairAccum<'_>,
) {
    let entry = &bufs.pair_table[0];
    let cache = &bufs.pair_cache.entries[0];
    let [sigma, eps, _, _] = entry.lj_wca;
    let rc = entry.harm_gauss[2];
    let (vc, fc) = (cache.lj_vc, cache.lj_fc);
    let cap = Vec4::splat(params.max_force);
    bufs.grid.for_each_neighbor_range(
        i,
        params.is_3d,
        params.is_pbc,
        VisitOrder::Half(i),
        |range| {
            let cell = pair::Cell::new(bufs.grid, params, i, range.start, pos);
            let (chunks, tail) = bufs.particles[range.clone()].as_chunks::<4>();
            for (k, group) in chunks.iter().enumerate() {
                let [dx, dy, dz] = cell.four(group);
                let r2 = dx * dx + dy * dy + dz * dz;
                let active = r2.cmpge(COINCIDENT_SQ) & r2.cmple(Vec4::splat(cache.max_r_cut_sq));
                if !active.any() {
                    continue;
                }
                let r = Vec4::select(active, r2, Vec4::ONE).sqrt();
                let (energy, force) = shifted_four(r, entry, cache);
                let force = force.clamp(-cap, cap);
                let norm = Vec4::ONE / r;
                let mask = (active & r.cmplt(Vec4::splat(rc))).bitmask();
                // Read the lanes one by one. After a transposition the compiler reloads them
                // across vectors that it has just stored, and the processor has to wait.
                let fx = (dx * norm * force).to_array();
                let fy = (dy * norm * force).to_array();
                let fz = (dz * norm * force).to_array();
                let (energy, force, r) = (energy.to_array(), force.to_array(), r.to_array());
                for (lane, q) in group.iter().enumerate() {
                    if mask & (1 << lane) != 0
                        && q.meta[0] == 0
                        && (force[lane] != 0.0 || energy[lane] != 0.0)
                    {
                        acc.add::<true>(
                            range.start + 4 * k + lane,
                            Vec3::new(fx[lane], fy[lane], fz[lane]),
                            energy[lane],
                            r[lane] * force[lane],
                        );
                    }
                }
            }
            for (k, q) in tail.iter().enumerate() {
                if q.meta[0] != 0 {
                    continue;
                }
                let dr = cell.scalar(q);
                let r2 = dr.length_squared();
                if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                    continue;
                }
                let r = r2.sqrt();
                let (v, f) = shifted_force_lj_with_cut(r, sigma, eps, rc, vc, fc);
                let f = f.clamp(-params.max_force, params.max_force);
                if f != 0.0 || v != 0.0 {
                    acc.add::<true>(range.end - tail.len() + k, (dr * (1.0 / r)) * f, v, r * f);
                }
            }
            ControlFlow::Continue(())
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_sim::CpuSimulation;
    use crate::{init_particles, parse_yaml_config, SimulationConfig};

    fn compare(cfg: &SimulationConfig, clustered: bool) {
        // An unpopulated second species selects the generic path for identical inputs.
        let mut scalar = cfg.clone();
        let mut extra = scalar.particles[0].clone();
        extra.name = "unused".to_owned();
        scalar.particles.push(extra);
        let mut init = init_particles(cfg, 42);
        if clustered {
            // Exercise coincident, clamped, cutoff-adjacent and multi-box lanes.
            let rc = cfg.to_gpu_pair_table()[0].harm_gauss[2];
            let x = [
                0.,
                0.,
                3e-5,
                0.05,
                0.48,
                rc.next_down(),
                rc,
                rc.next_up(),
                5.0 * cfg.simulation.size.width + 0.3,
            ];
            for (p, x) in init.particles.iter_mut().zip(x) {
                p.pos_radius[..3].copy_from_slice(&[x, 0.7, 0.0]);
            }
        }
        let mut a =
            CpuSimulation::from_particles(cfg, init.particles.clone(), init.aux.clone(), 42);
        let mut b = CpuSimulation::from_particles(&scalar, init.particles, init.aux, 42);
        for n in [0, 1, 7, 24] {
            a.step(n);
            b.step(n);
            assert!(
                a.engine_state().to_bytes() == b.engine_state().to_bytes(),
                "mismatch after step {} with {:?}",
                a.step_count(),
                cfg.simulation.boundary
            );
        }
    }

    #[test]
    fn cell_images_and_morse_dispatch_match_general_forces() {
        for yaml in [
            include_str!("../../../../../presets/01_morse_liquids.yml"),
            include_str!("../../../../../presets/10_benchmark_100k.yml"),
            include_str!("../../../../../tools/examples/lj-fluid.yml"),
        ] {
            let mut cfg = parse_yaml_config(yaml).unwrap();
            cfg.simulation.count = 271;
            cfg.simulation.initial_lattice = false;
            cfg.simulation.max_force = 500.0;
            let width = cfg.simulation.min_grid_size * 5.1;
            cfg.simulation.size = crate::BoxSize {
                width,
                height: width,
                depth: width,
            };
            for is_3d in [false, true] {
                cfg.simulation.three_dimensions = is_3d;
                cfg.simulation.boundary = BoundaryMode::Periodic;
                cfg.simulation.compensated_drift = false;
                compare(&cfg, false);
                compare(&cfg, true);
                cfg.simulation.compensated_drift = true;
                compare(&cfg, false);
                cfg.simulation.boundary = BoundaryMode::Reflect;
                compare(&cfg, false);
            }
        }
    }

    #[test]
    fn shifted_force_kernel_matches_scalar_during_motion_and_volume_moves() {
        for boundary in [
            BoundaryMode::Periodic,
            BoundaryMode::Reflect,
            BoundaryMode::SoftWall,
        ] {
            for is_3d in [false, true] {
                let mut cfg =
                    parse_yaml_config(include_str!("../../../../../tools/examples/lj-fluid.yml"))
                        .unwrap();
                cfg.simulation.three_dimensions = is_3d;
                cfg.simulation.boundary = boundary;
                cfg.simulation.initial_lattice = false;
                cfg.simulation.max_force = 3.5;
                cfg.simulation.count = 97;
                compare(&cfg, true);
                cfg.simulation.compensated_drift = true;
                compare(&cfg, true);
            }
        }
        let npt = parse_yaml_config(include_str!(
            "../../../../../presets/31_constant_pressure_fluid.yml"
        ))
        .unwrap();
        compare(&npt, false);
    }
}
