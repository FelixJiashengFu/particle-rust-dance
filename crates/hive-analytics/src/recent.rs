//! Bounded, chronological histories with contiguous reads. Moving an entire window on
//! every append is costly in a live simulation. Reclaim the prefix in batches instead.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize, Serializer};
use std::ops::Deref;

#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub(crate) struct Recent<T> {
    samples: Vec<T>,
    #[serde(skip)]
    first: usize,
}

impl<T> Recent<T> {
    pub(crate) fn new(samples: Vec<T>) -> Self {
        Self { samples, first: 0 }
    }

    pub(crate) fn clear(&mut self) {
        self.samples.clear();
        self.first = 0;
    }

    /// Compact before a one-off history edit such as branching or changing capacity.
    pub(crate) fn compact(&mut self) -> &mut Vec<T> {
        if self.first != 0 {
            self.samples.drain(..self.first);
            self.first = 0;
        }
        &mut self.samples
    }

    pub(crate) fn push_bounded(&mut self, point: T, capacity: usize)
    where
        T: Default,
    {
        let limit = capacity.max(1);
        if self.len() >= limit {
            // Release any per-species vectors immediately, even before compaction.
            let next = self.samples.len() - (limit - 1);
            self.samples[self.first..next].fill_with(T::default);
            self.first = next;
            let batch = limit.div_ceil(4);
            if self.first >= batch {
                self.compact();
            } else if self.samples.len() == self.samples.capacity() {
                self.samples.reserve_exact(batch);
            }
        }
        self.samples.push(point);
    }
}

impl<T> Deref for Recent<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.samples[self.first..]
    }
}

impl<T: Clone> Clone for Recent<T> {
    fn clone(&self) -> Self {
        Self::new(self.to_vec())
    }
}

impl<T: PartialEq> PartialEq for Recent<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Serialize> Serialize for Recent<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.deref().serialize(serializer)
    }
}
