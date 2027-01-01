//! Morse-only fluids need neither bond-order nor multi-potential dispatch.
use super::*;
use crate::gpu_flags::PAIR_MORSE;
use crate::potentials::morse;
use glam::Vec2;

pub(super) fn eligible(table: &[PairInteractionGpu]) -> bool {
    table
        .iter()
        .all(|p| p.meta[0] == PAIR_MORSE && p.meta[3] == 0)
}

pub(super) fn accumulate(
    i: usize,
    pos: Vec3,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    acc: &mut PairAccum<'_>,
) {
    let row = bufs.particles[i].type_id() as usize * params.n_species;
    let table = &bufs.pair_table[row..row + params.n_species];
    bufs.grid.for_each_neighbor_range(
        i,
        params.is_3d,
        params.is_pbc,
        VisitOrder::Half(i),
        |range| {
            let cell = pair::Cell::new(bufs.grid, params, i, range.start, pos);
            let group = &bufs.particles[range.clone()];
            if !params.is_3d {
                if let Some(shift) = cell.image() {
                    let cap = params.max_force;
                    for (k, q) in group.iter().enumerate() {
                        let dr =
                            (pos.truncate() - Vec2::from_slice(&q.pos_radius)) - shift.truncate();
                        let r2 = dr.length_squared();
                        let Some(entry) = table.get(q.type_id() as usize) else {
                            continue;
                        };
                        if r2 >= 1e-10 {
                            let [de, a, re, _] = entry.morse;
                            let r = r2.sqrt();
                            let (energy, f) = morse(r, de, a, re);
                            let force = f.clamp(-cap, cap);
                            let vector = (dr * (1.0 / r)) * force;
                            acc.add::<true>(range.start + k, vector.extend(0.0), energy, r * force);
                        }
                    }
                    return ControlFlow::Continue(());
                }
            }
            for (k, q) in group.iter().enumerate() {
                let Some(entry) = table.get(q.type_id() as usize) else {
                    continue;
                };
                let dr = cell.scalar(q);
                let r2 = dr.length_squared();
                if r2 < 1e-10 {
                    continue;
                }
                let [de, a, re, _] = entry.morse;
                let r = r2.sqrt();
                let (v, f) = morse(r, de, a, re);
                let f = f.clamp(-params.max_force, params.max_force);
                if f != 0.0 || v != 0.0 {
                    acc.add::<true>(range.start + k, (dr * (1.0 / r)) * f, v, r * f);
                }
            }
            ControlFlow::Continue(())
        },
    );
}
