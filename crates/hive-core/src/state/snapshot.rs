//! Gather each column directly from the source buffers, keeping auxiliary records aligned.
#![forbid(unsafe_code)]

use super::ParticleSnapshot;
use crate::{AuxParticleGpu, ParticleGpu, SimulationConfig, SpeciesGpu};

/// Source indices in ascending persistent-ID order for a permutation of `0..n`.
/// Imported frames may have sparse or repeated IDs. The caller supplies its own tie-breaking
/// order in that case. Memory use depends on the particle count, never on the largest ID.
pub fn dense_id_order(particles: &[ParticleGpu]) -> Option<Vec<usize>> {
    dense_id_permutation(particles.iter().map(ParticleGpu::orig_id))
}

/// Inverse permutation of a dense ID column, shared by checkpoints and trajectory writers.
/// Missing, repeated or out-of-range IDs require the caller's fallback ordering.
pub fn dense_id_permutation(ids: impl ExactSizeIterator<Item = u32>) -> Option<Vec<usize>> {
    let mut order = vec![usize::MAX; ids.len()];
    for (i, id) in ids.enumerate() {
        let source = order.get_mut(id as usize)?;
        if *source != usize::MAX {
            return None;
        }
        *source = i;
    }
    Some(order)
}

// A frame can override the configured radius or mass. The snapshot format has one
// slot per species, so keep the configuration for absent or mixed values.
#[derive(Clone, Copy, Default)]
enum Shared {
    #[default]
    Unseen,
    Value(f32),
    Mixed,
}

impl Shared {
    fn observe(&mut self, value: f32) {
        match self {
            Self::Unseen => *self = Self::Value(value),
            Self::Value(old) if *old != value => *self = Self::Mixed,
            _ => {}
        }
    }
}

impl ParticleSnapshot {
    /// A GPU readback in persistent-ID order, preserving input order for equal IDs.
    pub fn from_readback(
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        cfg: &SimulationConfig,
        step: u64,
        sim_time: f64,
    ) -> Self {
        // Compensation residuals, when present, follow the primary records.
        let particles = &particles[..particles.len().min(aux.len())];
        let order = dense_id_order(particles).unwrap_or_else(|| {
            let mut indices: Vec<_> = (0..particles.len()).collect();
            indices.sort_by_key(|&i| particles[i].orig_id());
            indices
        });
        let fields = cfg
            .simulation
            .magnetic_rotation
            .then(|| cfg.to_gpu_species());
        let records = order.into_iter().map(|i| (&particles[i], &aux[i]));
        Self::from_records(
            records,
            cfg,
            fields.as_deref().unwrap_or_default(),
            step,
            sim_time,
        )
    }

    pub(crate) fn from_records<'a>(
        records: impl ExactSizeIterator<Item = (&'a ParticleGpu, &'a AuxParticleGpu)>,
        cfg: &SimulationConfig,
        fields: &[SpeciesGpu],
        step: u64,
        sim_time: f64,
    ) -> Self {
        let is_3d = cfg.simulation.three_dimensions;
        let box_size = cfg.simulation.size.as_array(is_3d);
        let n = records.len();
        let mut positions = Vec::with_capacity(n);
        let mut velocities = Vec::with_capacity(n);
        let mut forces = Vec::with_capacity(n);
        let mut potential_energies = Vec::with_capacity(n);
        let mut unwrapped_positions = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut orig_ids = Vec::with_capacity(n);
        let mut local_counts = Vec::with_capacity(n);
        let mut cluster_ids = Vec::with_capacity(n);
        let mut any_cluster = false;
        let mut properties = vec![[Shared::Unseen; 2]; cfg.particles.len()];

        for (p, a) in records {
            positions.push([p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]]);
            velocities.push([p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]]);
            forces.push(p.reported_force(fields));
            potential_energies.push(p.force_pot[3]);
            unwrapped_positions.push([
                a.unwrapped_local[0],
                a.unwrapped_local[1],
                a.unwrapped_local[2],
            ]);
            if let Some([radius, inv_mass]) = properties.get_mut(p.type_id() as usize) {
                radius.observe(p.pos_radius[3]);
                inv_mass.observe(p.vel_inv_mass[3]);
            }
            types.push(p.meta[0]);
            orig_ids.push(p.meta[1]);
            local_counts.push(a.unwrapped_local[3]);
            if p.meta[2] != u32::MAX {
                any_cluster = true;
            }
            cluster_ids.push(p.meta[2]);
        }

        let mut masses: Vec<_> = cfg.particles.iter().map(|s| s.def.mass).collect();
        let mut radii: Vec<_> = cfg.particles.iter().map(|s| s.def.radius).collect();
        for (i, [radius, inv_mass]) in properties.into_iter().enumerate() {
            if let Shared::Value(r) = radius {
                if r.is_finite() && r >= 0.0 {
                    radii[i] = r;
                }
            }
            if let Shared::Value(inv) = inv_mass {
                // Do not round a configured mass by taking the reciprocal twice.
                if inv > 0.0
                    && inv.is_finite()
                    && inv != masses[i].recip()
                    && inv.recip().is_finite()
                {
                    masses[i] = inv.recip();
                }
            }
        }

        ParticleSnapshot {
            positions,
            velocities,
            forces,
            potential_energies,
            unwrapped_positions,
            types,
            orig_ids,
            local_counts,
            cluster_ids: if any_cluster { Some(cluster_ids) } else { None },
            step,
            sim_time,
            box_size,
            is_3d,
            boundary: cfg.simulation.boundary,
            species_names: cfg.species_names().into(),
            species_masses: masses.into(),
            species_radii: radii.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_keeps_columns_aligned_for_dense_sparse_and_repeated_ids() {
        let cfg =
            crate::parse_yaml_config(include_str!("../../../../tools/examples/neighbor-list.yml"))
                .unwrap();
        for (ids, expected) in [
            ([2, 0, 1], [1, 2, 0]),
            ([2, 0, 0], [1, 2, 0]),
            ([u32::MAX, 9, 3], [2, 1, 0]),
        ] {
            let mut particles = [ParticleGpu::default(); 3];
            let mut aux = [AuxParticleGpu::default(); 9];
            for (i, p) in particles.iter_mut().enumerate() {
                let x = i as f32;
                p.meta = [0, ids[i], i as u32, 0];
                p.pos_radius = [x, 0., 0., 1.];
                p.vel_inv_mass = [x + 1., 0., 0., 1.];
                p.force_pot = [x + 2., 0., 0., x + 3.];
                aux[i].unwrapped_local = [x + 4., 0., 0., x + 5.];
            }
            let frame = ParticleSnapshot::from_readback(&particles, &aux, &cfg, 29, 0.75);
            assert_eq!((frame.step, frame.sim_time), (29, 0.75));
            assert_eq!(frame.orig_ids, expected.map(|i| ids[i]));
            assert_eq!(frame.cluster_ids.unwrap(), expected.map(|i| i as u32));
            for (k, i) in expected.into_iter().enumerate() {
                let x = i as f32;
                assert_eq!(frame.positions[k][0], x);
                assert_eq!(frame.velocities[k][0], x + 1.);
                assert_eq!(frame.forces[k][0], x + 2.);
                assert_eq!(frame.potential_energies[k], x + 3.);
                assert_eq!(frame.unwrapped_positions[k][0], x + 4.);
                assert_eq!(frame.local_counts[k], x + 5.);
            }
        }
    }
}
