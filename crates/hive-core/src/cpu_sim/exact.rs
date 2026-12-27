//! Sums whose result does not depend on the order of the terms.
//!
//! Every term is rounded to a multiple of a power of two and added as an integer. Integer addition
//! is associative, so that neither the storage order of the particles nor the number of threads
//! changes a bit of the total. Production codes use the same idea to repeat trajectories exactly:
//! Le Grand, Götz and Walker, Comput. Phys. Commun. 184, 374 (2013), and Bowers et al., Proc.
//! SC06 (2006). This is an independent implementation.

use glam::Vec4;
use rayon::prelude::*;

/// Largest number of radial potentials that one pair can add up.
const POTENTIALS: f32 = 16.0;
/// Room above such a pair. With one potential per pair, a sum holds 2^12 partners or more that all
/// push the same way at the cap.
const HEADROOM_BITS: i32 = 8;
/// Digits below the largest term in [`total`]. An `i128` then holds the sum over any number of
/// particles.
const TOTAL_DIGITS: i32 = 90;

/// Integer units for the forces, the energies and the virials of pairs.
///
/// Energies are scaled down by a power of two first, which is exact. All terms of a pair then share
/// one factor and are converted together.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct FixedPoint {
    to_units: f64,
    from_units: f64,
    /// Cap for energies and virials after the scaling.
    energy_cap: f32,
    /// Factor for energies and virials, a power of two not above one.
    energy_scale: f32,
}

impl FixedPoint {
    /// Units for pair forces capped at `max_force` per potential and a longest cutoff `range`.
    pub(super) fn new(max_force: f32, range: f32) -> Self {
        // Every potential of a pair has the cap of its own.
        let max_force = max_force.min(f32::MAX / (2.0 * POTENTIALS));
        let bits = |x: f32| f64::from(x).log2().ceil() as i32;
        let to_units = 2.0f64.powi(62 - HEADROOM_BITS - bits(POTENTIALS * max_force));
        Self {
            to_units,
            from_units: 1.0 / to_units,
            energy_cap: max_force,
            energy_scale: 2.0f32.powi(-bits(range.max(1.0))),
        }
    }

    /// Prepares an energy or a virial for [`Self::quantize`]. A potential that reaches the cap of
    /// the force does so at an energy below this force times the range. Larger values come only
    /// from overlapping particles, and there the force is no longer that of the energy either.
    #[inline(always)]
    pub(super) fn scale(&self, energy: f32) -> f32 {
        (energy * self.energy_scale).clamp(-self.energy_cap, self.energy_cap)
    }

    /// [`Self::scale`] for four pairs.
    #[inline(always)]
    pub(super) fn scale_four(&self, energies: Vec4) -> Vec4 {
        let cap = Vec4::splat(self.energy_cap);
        (energies * self.energy_scale).clamp(-cap, cap)
    }

    /// Rounds force components and scaled energies toward zero, so that `-x` gives exactly the
    /// negative of `x`. A NaN contributes nothing.
    #[inline(always)]
    pub(super) fn quantize(&self, terms: Vec4) -> [i64; 4] {
        let [x, y, z, w] = terms.to_array();
        let [x, y, z, w] = [f64::from(x), f64::from(y), f64::from(z), f64::from(w)];
        let unit = self.to_units;
        [
            (x * unit) as i64,
            (y * unit) as i64,
            (z * unit) as i64,
            (w * unit) as i64,
        ]
    }

    #[inline(always)]
    pub(super) fn restore(&self, sum: [i64; 4]) -> [f32; 4] {
        let [x, y, z, w] = sum.map(|s| s as f64 * self.from_units);
        [
            x as f32,
            y as f32,
            z as f32,
            (w / f64::from(self.energy_scale)) as f32,
        ]
    }

    pub(super) fn restore_virial(&self, sum: i128) -> f64 {
        sum as f64 * self.from_units / f64::from(self.energy_scale)
    }
}

/// Adds up `K` quantities of every item in exact arithmetic. Terms that are not finite are left
/// out.
///
/// The largest term of a quantity decides its unit, so that energies of any size keep their digits.
/// Like the sums, a maximum does not depend on the order.
pub(super) fn total<T: Sync, const K: usize>(
    items: &[T],
    terms: impl Fn(&T) -> [f64; K] + Sync,
) -> [f64; K] {
    let finite = |item: &T| terms(item).map(|x| if x.is_finite() { x } else { 0.0 });
    let largest = items
        .par_iter()
        .with_min_len(2048)
        .fold(|| [0.0; K], |a, item| larger(a, finite(item).map(f64::abs)))
        .reduce(|| [0.0; K], larger);
    let units = largest.map(|x| {
        let digits = if x > 0.0 { x.log2().ceil() as i32 } else { 0 };
        2.0f64.powi(TOTAL_DIGITS - digits.max(-900))
    });
    let add = |mut sum: [i128; K], other: [i128; K]| {
        for (a, b) in sum.iter_mut().zip(other) {
            *a += b;
        }
        sum
    };
    let sum = items
        .par_iter()
        .with_min_len(2048)
        .fold(
            || [0i128; K],
            |sum, item| {
                let terms = finite(item);
                add(sum, std::array::from_fn(|k| (terms[k] * units[k]) as i128))
            },
        )
        .reduce(|| [0i128; K], add);
    std::array::from_fn(|k| sum[k] as f64 / units[k])
}

fn larger<const K: usize>(a: [f64; K], b: [f64; K]) -> [f64; K] {
    std::array::from_fn(|k| a[k].max(b[k]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(i: usize) -> f64 {
        let x = (i as f64 * 12.9898).sin() * 43_758.545_3;
        (x - x.floor() - 0.5) * 10f64.powi((i % 9) as i32 - 4)
    }

    #[test]
    fn totals_do_not_depend_on_the_order_or_on_the_threads() {
        let mut items: Vec<f64> = (0..20_011).map(term).collect();
        let forward = total(&items, |&x| [x, 1.0]);
        items.reverse();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build();
        let backward = pool
            .expect("thread pool")
            .install(|| total(&items, |&x| [x, 1.0]));
        assert_eq!(forward.map(f64::to_bits), backward.map(f64::to_bits));
        assert_eq!(forward[1], 20_011.0);
        let reference: f64 = items.iter().sum();
        assert!((forward[0] - reference).abs() < 1e-7);
        assert_eq!(total(&[f64::NAN, 2.0, f64::INFINITY], |&x| [x]), [2.0]);
    }

    #[test]
    fn opposite_pair_terms_cancel_exactly() {
        for max_force in [1e-3, 50.0, 1e5, f32::MAX] {
            let units = FixedPoint::new(max_force, 2.5);
            for i in 0..500 {
                let cap = Vec4::splat(POTENTIALS * units.energy_cap);
                let v = Vec4::from_array([0, 1, 2, 3].map(|k| term(i * 7 + k) as f32));
                let v = v.clamp(-cap, cap);
                assert_eq!(units.quantize(v), units.quantize(-v).map(|x| -x));
            }
            assert_eq!(units.quantize(Vec4::NAN), [0; 4]);
            // The headroom holds many pairs at the cap.
            let extreme = [f32::MAX, f32::MIN, f32::INFINITY].map(|e| units.scale(e));
            let [a, b, c] = extreme;
            let sums = units.quantize(Vec4::new(a, b, c, units.energy_cap));
            assert!(sums.iter().all(|x| x.checked_mul(4000).is_some()));
        }
    }

    #[test]
    fn ordinary_terms_keep_single_precision() {
        let units = FixedPoint::new(1e5, 2.5);
        for x in [1.0f32, -0.013, 7.3e3, 2.0e-3] {
            let energy = units.scale(x);
            assert_eq!(units.scale_four(Vec4::splat(x)), Vec4::splat(energy));
            let back = units.restore(units.quantize(Vec4::new(x, x, -x, energy)));
            for (y, x) in back.into_iter().zip([x, x, -x, x]) {
                assert!(((y - x) / x).abs() < 2e-7, "{x} became {y}");
            }
        }
    }
}
