//! Reference positions keyed by persistent ID. Ordinary runs use exactly 0..N,
//! even when the initial frame is in spatial order. Foreign IDs can be sparse.
use std::collections::HashMap;

type Position = [f32; 3];

#[derive(Debug, Clone)]
pub(super) enum Coordinates {
    Dense(Vec<Position>),
    Sparse(HashMap<u32, Position>),
}

impl Coordinates {
    pub(super) fn from_records(
        records: impl ExactSizeIterator<Item = (u32, Position)> + Clone,
    ) -> Self {
        let n = records.len();
        let mut dense = Vec::with_capacity(n);
        // Readbacks and saved origins usually arrive in ID order.
        for (id, p) in records.clone() {
            if id as usize != dense.len() {
                return Self::permuted(records, dense);
            }
            dense.push(p);
        }
        Self::Dense(dense)
    }

    fn permuted(
        records: impl ExactSizeIterator<Item = (u32, Position)> + Clone,
        mut dense: Vec<Position>,
    ) -> Self {
        let n = records.len();
        dense.resize(n, [0.; 3]);
        let mut seen = vec![false; n];
        for (id, p) in records.clone() {
            let i = id as usize;
            if i >= n || seen[i] {
                // Preserve the map's last-record semantics for repeated IDs. Do not
                // use the largest ID to size any allocation.
                return Self::Sparse(records.collect());
            }
            seen[i] = true;
            dense[i] = p;
        }
        Self::Dense(dense)
    }

    #[inline]
    pub(super) fn get(&self, id: u32) -> Option<&Position> {
        match self {
            Self::Dense(positions) => positions.get(id as usize),
            Self::Sparse(positions) => positions.get(&id),
        }
    }

    pub(super) fn ordered(&self) -> Vec<(u32, Position)> {
        match self {
            Self::Dense(positions) => positions
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as u32, p))
                .collect(),
            Self::Sparse(positions) => {
                let mut order: Vec<_> = positions.iter().map(|(&k, &v)| (k, v)).collect();
                order.sort_unstable_by_key(|&(id, _)| id);
                order
            }
        }
    }
}
