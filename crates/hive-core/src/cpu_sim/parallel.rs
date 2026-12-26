//! For cheap per-particle passes the cost of scheduling a work item can exceed
//! the cost of updating hundreds of particles. Keep small slices on the caller.
use rayon::prelude::*;

#[inline]
pub(super) fn for_each_mut<T: Send>(
    items: &mut [T],
    grain: usize,
    update: impl Fn(&mut T) + Send + Sync,
) {
    if items.len() < 2 * grain || rayon::current_num_threads() == 1 {
        items.iter_mut().for_each(update);
    } else {
        items.par_iter_mut().with_min_len(grain).for_each(update);
    }
}

#[inline]
pub(super) fn for_each_pair_mut<T: Send, U: Send>(
    a: &mut [T],
    b: &mut [U],
    grain: usize,
    update: impl Fn((&mut T, &mut U)) + Send + Sync,
) {
    debug_assert_eq!(a.len(), b.len());
    if a.len() < 2 * grain || rayon::current_num_threads() == 1 {
        a.iter_mut().zip(b).for_each(update);
    } else {
        a.par_iter_mut()
            .zip(b.par_iter_mut())
            .with_min_len(grain)
            .for_each(update);
    }
}
