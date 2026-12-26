//! Per-pair force accumulation for the CPU force loop, including the `r^2`-only fast path.

use super::*;
use crate::gpu_flags::PAIR_MORSE;
use crate::potentials::{EXP_CLAMP_MIN, EXP_REPULSIVE_MAX};

/// In a dense Morse system the repulsive forces can be thousands of times
/// larger than their resultant. In compensated mode, round only after
/// projecting each steep, unswitched core force onto the Cartesian axes.
#[inline]
pub(super) fn morse_core(
    entry: &PairInteractionGpu,
    dr: Vec3,
    r: f32,
    cap: f32,
) -> Option<(Vec3, f32)> {
    if entry.meta[0] != PAIR_MORSE
        || entry.meta[3] != PAIR_MORSE
        || r > entry.morse[2].min(entry.sw_angle[2])
    {
        return None;
    }
    let [de, a, re, _] = entry.morse.map(f64::from);
    let d = dr.as_dvec3();
    let length = d.length();
    let q = (a * (re - length))
        .clamp(f64::from(EXP_CLAMP_MIN), f64::from(EXP_REPULSIVE_MAX))
        .exp();
    let force = (2.0 * a * de * q * (q - 1.0)).clamp(-f64::from(cap), f64::from(cap));
    Some((
        (d * (force / length)).as_vec3(),
        (de * q * (q - 2.0)) as f32,
    ))
}

pub(super) struct PairAccum<'a> {
    pub(super) net_force: Vec3,
    pub(super) pe: f32,
    pub(super) virial: f32,
    pub(super) scratch: Option<&'a mut ForceChunkScratch>,
    pub(super) row: Option<[f32; MAX_SPECIES_COUNT]>,
}

impl PairAccum<'_> {
    #[inline(always)]
    pub(super) fn add<const HALF: bool>(
        &mut self,
        j: usize,
        force: Vec3,
        v: f32,
        virial_term: f32,
    ) {
        self.net_force += force;
        self.pe += 0.5 * v;
        if HALF {
            let out = self.scratch.as_deref_mut().expect("half-shell workspace");
            out.slots.add(j, (-force).extend(0.5 * v));
            self.virial += virial_term;
        } else {
            self.virial += 0.5 * virial_term;
        }
    }
}

/// One neighbor `j` of the current particle, already filtered by cutoff.
#[derive(Copy, Clone)]
pub(super) struct PairSample {
    pub(super) i: usize,
    pub(super) j: usize,
    pub(super) type_j: usize,
    pub(super) idx: usize,
    pub(super) dr: Vec3,
    pub(super) r2: f32,
}

#[inline(always)]
pub(super) fn eval_pair_interaction<const HALF: bool, const SW: bool>(
    pair: PairSample,
    evaluate: bool,
    collect: bool,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    acc: &mut PairAccum<'_>,
) {
    let PairSample {
        i,
        j,
        type_j,
        idx,
        dr,
        r2,
    } = pair;
    let cache = &bufs.pair_cache.entries[idx];
    let entry = &bufs.pair_table[idx];
    let max_force = params.max_force;
    if cache.r2_only && !collect {
        if let Some((v, f_over_r)) = eval_pairwise_r2_fast(entry, cache, r2, max_force) {
            if f_over_r != 0.0 || v != 0.0 {
                acc.add::<HALF>(j, dr * f_over_r, v, r2 * f_over_r);
            }
            return;
        }
    }
    let r = r2.sqrt();
    if evaluate {
        if params.compensated {
            if let Some((force, energy)) = morse_core(entry, dr, r, max_force) {
                acc.add::<HALF>(j, force, energy, dr.dot(force));
                return;
            }
        }
        let b = acc.row.as_ref().map_or(0.0, |row| row[type_j]);
        let (v, f) = coordination::pair(
            entry,
            cache,
            r,
            b,
            max_force,
            [&bufs.particles[i], &bufs.particles[j]],
            &bufs.aux[j],
        );
        if f != 0.0 || v != 0.0 {
            let inv_r = 1.0 / r;
            acc.add::<HALF>(j, (dr * inv_r) * f, v, r * f);
        }
    }
    if collect {
        let out = acc.scratch.as_deref_mut().expect("angular workspace");
        record_sw_neighbor(&mut out.neighbors, j, type_j, dr, r, entry);
    }
}
