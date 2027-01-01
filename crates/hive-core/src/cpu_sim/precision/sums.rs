//! A small correction per component recovers the low bits of cancelling terms.
//! Split the reductions at fixed indices, never at worker-dependent boundaries.
use super::{Precision, PrecisionTotals};
use crate::SimulationConfig;

#[derive(Copy, Clone)]
pub(super) struct Sum<const K: usize> {
    high: [f64; K],
    low: [f64; K],
}

impl<const K: usize> Sum<K> {
    pub fn new() -> Self {
        Self {
            high: [0.; K],
            low: [0.; K],
        }
    }

    #[inline(always)]
    pub fn add(&mut self, values: [f64; K]) {
        for ((hi, lo), value) in self.high.iter_mut().zip(&mut self.low).zip(values) {
            let next = *hi + value;
            let rounded = next - *hi;
            *lo += (*hi - (next - rounded)) + (value - rounded);
            *hi = next;
        }
    }

    pub fn finish(self) -> [f64; K] {
        std::array::from_fn(|i| self.high[i] + self.low[i])
    }
}

pub(super) fn total<T: Sync, const K: usize>(
    items: &[T],
    term: &(impl Fn(&T) -> [f64; K] + Sync),
) -> [f64; K] {
    fn part<T: Sync, const K: usize>(
        items: &[T],
        term: &(impl Fn(&T) -> [f64; K] + Sync),
    ) -> Sum<K> {
        let mut result = Sum::new();
        if items.len() <= 1024 {
            for item in items {
                result.add(term(item));
            }
        } else {
            let (left, right) = items.split_at(items.len() / 2);
            let (a, b) = rayon::join(|| part(left, term), || part(right, term));
            result = a;
            result.add(b.high);
            result.add(b.low);
        }
        result
    }
    part(items, term).finish()
}

impl Precision {
    pub(super) fn totals(&self, cfg: &SimulationConfig) -> PrecisionTotals {
        let [sum_v2, kinetic_energy, potential_energy, x, y, z] =
            total(&self.state.particles, &|p| {
                let v2 = p.velocity.length_squared();
                let momentum = p.velocity * p.mass;
                [
                    v2,
                    0.5 * p.mass * v2,
                    p.potential_energy,
                    momentum.x,
                    momentum.y,
                    momentum.z,
                ]
            });
        let virial = self.state.virial;
        let volume = cfg.simulation.size.volume_f64(self.geom.axes == 3);
        PrecisionTotals {
            sum_v2,
            kinetic_energy,
            potential_energy,
            total_energy: kinetic_energy + potential_energy,
            virial,
            pressure: (2.0 * kinetic_energy + virial) / (self.geom.axes as f64 * volume),
            momentum: [x, y, z],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_across_fixed_blocks_retains_small_terms() {
        let mut v = vec![1.0; 4097];
        v[0] = 1e30;
        v[4096] = -1e30;
        assert_eq!(total(&v, &|x| [*x]), [4095.0]);
    }
}
