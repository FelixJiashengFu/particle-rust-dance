use bytemuck::{Pod, Zeroable};

pub use crate::gpu_flags::{
    COORD_MODE_CONSERVATIVE, COORD_MODE_MASK, COORD_MODE_NONE, COORD_MODE_SIMPLE, INDIV_ELECTRIC,
    INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX, PAIR_BUCKINGHAM,
    PAIR_COORDINATION, PAIR_COULOMB, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE,
    PAIR_MORSE, PAIR_PRECISION_ALL, PAIR_PRECISION_CHARGES, PAIR_PRECISION_COORDINATION,
    PAIR_PRECISION_IMAGES, PAIR_PRECISION_METALS, PAIR_PRECISION_RECIPROCAL, PAIR_STILLINGER_WEBER,
    PAIR_SUTTON_CHEN, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA, SIM_FLAG_COMPENSATED_DRIFT,
    SIM_FLAG_MAGNETIC_ROTATION,
};

/// 64-byte primary particle state shared between CPU and WGSL compute/render shaders.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ParticleGpu {
    /// `[x, y, z, radius]`
    pub pos_radius: [f32; 4],
    /// `[vx, vy, vz, inv_mass]`
    pub vel_inv_mass: [f32; 4],
    /// `[fx, fy, fz, potential_energy]`. With magnetic rotation this stores
    /// only the kick. Use `reported_force` for the instantaneous total.
    pub force_pot: [f32; 4],
    /// `[type_id, orig_id, cluster_id (u32::MAX = unassigned), dU/dz as f32 bits]`.
    /// The fourth lane is used only for conservative coordination forces. In a metal it holds the
    /// slope of the embedding energy with respect to the density.
    pub meta: [u32; 4],
}

impl ParticleGpu {
    pub fn type_id(&self) -> u32 {
        self.meta[0]
    }

    pub fn orig_id(&self) -> u32 {
        self.meta[1]
    }

    pub fn cluster_id(&self) -> Option<u32> {
        let c = self.meta[2];
        if c == u32::MAX {
            None
        } else {
            Some(c)
        }
    }

    /// Reads `meta[3]` as the f32 coordination response (`dU/dz`) or metal embedding slope (`dF/drho`).
    #[inline]
    pub fn response_slope(&self) -> f32 {
        f32::from_bits(self.meta[3])
    }

    /// Encodes an f32 coordination response (`dU/dz`) or metal embedding slope (`dF/drho`) into `meta[3]`.
    #[inline]
    pub fn set_response_slope(&mut self, slope: f32) {
        self.meta[3] = slope.to_bits();
    }
}

/// 16-byte auxiliary per-particle state: unwrapped position for MSD and local coordination count.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct AuxParticleGpu {
    /// `[unwrapped_x, unwrapped_y, unwrapped_z, local_count]`
    pub unwrapped_local: [f32; 4],
}

impl AuxParticleGpu {
    /// In compensated mode the usual N records are followed by N pairs of
    /// residuals (wrapped then unwrapped). Keeping this prefix unchanged lets
    /// snapshots, renderers and analysis read the same layout in both modes.
    pub const fn records_per_particle(compensated: bool) -> usize {
        if compensated {
            3
        } else {
            1
        }
    }

    /// Index of the wrapped-position compensation residual for `particle_index` in a 3x `aux` buffer.
    #[inline]
    pub const fn wrapped_residual_index(particle_count: usize, particle_index: usize) -> usize {
        particle_count + 2 * particle_index
    }

    /// Index of the unwrapped-position compensation residual for `particle_index` in a 3x `aux` buffer.
    #[inline]
    pub const fn unwrapped_residual_index(particle_count: usize, particle_index: usize) -> usize {
        particle_count + 2 * particle_index + 1
    }
}

/// 144-byte per-species properties and individual force parameters (all 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SpeciesGpu {
    pub color: [f32; 4],
    /// `[radius, mass, inv_mass, charge]`
    pub phys: [f32; 4],
    /// `[convert_to_type (-1 = none), indiv_flags, refresh_cached_radius, refresh_cached_mass]`
    pub convert_meta: [i32; 4],
    /// `[convert_chance, electrostatic_self_energy, 0.0, 0.0]`. The GPU engine fills the second
    /// lane, because it depends on the Ewald splitting of the run.
    pub convert_params: [f32; 4],
    /// `[gx, gy, gz, vortex_inward_pull]`
    pub gravity_vec: [f32; 4],
    /// `[ex, ey, ez, 0.0]`
    pub electric_vec: [f32; 4],
    /// `[bx, by, bz, effective_charge_if_using_magnetic_rotation_else_zero]`
    pub magnetic_vec: [f32; 4],
    /// `[cx, cy, cz, vortex_strength]`
    pub vortex_params: [f32; 4],
    /// `[tx, ty, tz, trap_k]`
    pub trap_params: [f32; 4],
}

impl SpeciesGpu {
    #[inline]
    pub fn indiv_flags(&self) -> u32 {
        self.convert_meta[1] as u32
    }

    #[inline]
    pub fn set_indiv_flags(&mut self, flags: u32) {
        self.convert_meta[1] = flags as i32;
    }

    /// Per-species electrostatic self-energy stored in `convert_params[1]`.
    #[inline]
    pub fn electrostatic_self_energy(&self) -> f32 {
        self.convert_params[1]
    }

    /// Sets per-species electrostatic self-energy in `convert_params[1]`.
    #[inline]
    pub fn set_electrostatic_self_energy(&mut self, energy: f32) {
        self.convert_params[1] = energy;
    }

    /// Vortex inward pull stored in `gravity_vec[3]`.
    #[inline]
    pub fn vortex_inward_pull(&self) -> f32 {
        self.gravity_vec[3]
    }

    /// Sets vortex inward pull in `gravity_vec[3]`.
    #[inline]
    pub fn set_vortex_inward_pull(&mut self, pull: f32) {
        self.gravity_vec[3] = pull;
    }

    /// Effective charge used by midpoint magnetic rotation stored in `magnetic_vec[3]`.
    #[inline]
    pub fn magnetic_rotation_charge(&self) -> f32 {
        self.magnetic_vec[3]
    }

    /// Sets effective charge for midpoint magnetic rotation in `magnetic_vec[3]`.
    #[inline]
    pub fn set_magnetic_rotation_charge(&mut self, charge: f32) {
        self.magnetic_vec[3] = charge;
    }
}

/// 256-byte pairwise + Stillinger-Weber + bond visualization + Coulomb entry for `(type_a * N + type_b)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PairInteractionGpu {
    /// `[flags, bond_style (0=Solid,1=Dashed,2=Glow), has_bond (0/1), switched_term_mask]`
    pub meta: [u32; 4],
    /// `[lj_sigma, lj_epsilon, wca_sigma, wca_epsilon]`
    pub lj_wca: [f32; 4],
    /// `[morse_de, morse_a, morse_re, max_cutoff_sq (0 = unbounded)]`
    pub morse: [f32; 4],
    /// `[tersoff_A, tersoff_B, tersoff_lambda1, tersoff_lambda2]`, or with `PAIR_SUTTON_CHEN`
    /// `[epsilon, a, n, m]`. The two kinds never occur in one table.
    pub tersoff_a: [f32; 4],
    /// `[tersoff_beta, tersoff_n, tersoff_cutoff_r, tersoff_cutoff_d]`, or with `PAIR_SUTTON_CHEN`
    /// `[c * epsilon of a like pair, 0, 0, 0]`.
    pub tersoff_b: [f32; 4],
    /// `[yukawa_strength, yukawa_kappa, yukawa_cutoff, harmonic_k]`
    pub yukawa_harm: [f32; 4],
    /// `[harmonic_r0, harmonic_cutoff, lj_shifted_force_cutoff (0 = legacy), yukawa_v_shift]`
    pub harm_gauss: [f32; 4],
    /// `[mie_sigma, mie_epsilon, mie_n, mie_m]`
    pub mie_gauss: [f32; 4],
    /// `[buck_a, buck_b, buck_c, buck_r_min]`
    pub buckingham: [f32; 4],
    /// `[gauss_a, gauss_sigma, gauss_r0, mie_c]`
    pub gaussian: [f32; 4],
    /// `[sw_epsilon, sw_sigma, sw_a_cut, sw_big_a]`
    pub sw_two: [f32; 4],
    /// `[sw_big_b, sw_p, sw_q, sw_lambda]`
    pub sw_three: [f32; 4],
    /// `[sw_gamma, sw_cos_theta0, switch_on, switch_off]`
    pub sw_angle: [f32; 4],
    /// `[bond_cutoff, bond_radius, coordination_cutoff_r, coordination_cutoff_d]`
    pub bond_params: [f32; 4],
    /// `[r, g, b, a]`
    pub bond_color: [f32; 4],
    /// `[k_e·q_i·q_j, damping α, cutoff, w]`. `w > 0` is the edge force of a damped shifted force,
    /// `w <= 0` with `α = 0` a reaction field, `w = 0` with `α > 0` the near part of an Ewald sum.
    pub coulomb: [f32; 4],
}

impl PairInteractionGpu {
    #[inline]
    pub fn flags(&self) -> u32 {
        self.meta[0]
    }

    /// Validates mutually exclusive overloaded lane flags on this pair entry.
    pub fn validate_flags(&self) -> Result<(), &'static str> {
        let flags = self.meta[0];
        if (flags & PAIR_TERSOFF_SIMPLE) != 0 && (flags & PAIR_SUTTON_CHEN) != 0 {
            return Err("PairInteractionGpu cannot enable both PAIR_TERSOFF_SIMPLE and PAIR_SUTTON_CHEN (shared tersoff_a/tersoff_b lanes)");
        }
        Ok(())
    }

    /// Packs Tersoff parameters into `tersoff_a`/`tersoff_b` and sets `PAIR_TERSOFF_SIMPLE`.
    /// Panics if `PAIR_SUTTON_CHEN` is already set on this entry.
    pub fn set_tersoff(&mut self, a: [f32; 4], b: [f32; 4]) {
        assert_eq!(
            self.meta[0] & PAIR_SUTTON_CHEN,
            0,
            "cannot pack PAIR_TERSOFF_SIMPLE into a PairInteractionGpu entry with PAIR_SUTTON_CHEN"
        );
        self.meta[0] |= PAIR_TERSOFF_SIMPLE;
        self.tersoff_a = a;
        self.tersoff_b = b;
    }

    /// Packs Sutton-Chen metal parameters into `tersoff_a`/`tersoff_b` and sets `PAIR_SUTTON_CHEN`.
    /// Panics if `PAIR_TERSOFF_SIMPLE` is already set on this entry.
    pub fn set_sutton_chen(
        &mut self,
        epsilon: f32,
        a: f32,
        n: f32,
        m: f32,
        embedding_strength: f32,
    ) {
        assert_eq!(
            self.meta[0] & PAIR_TERSOFF_SIMPLE,
            0,
            "cannot pack PAIR_SUTTON_CHEN into a PairInteractionGpu entry with PAIR_TERSOFF_SIMPLE"
        );
        self.meta[0] |= PAIR_SUTTON_CHEN;
        self.tersoff_a = [epsilon, a, n, m];
        self.tersoff_b = [embedding_strength, 0.0, 0.0, 0.0];
    }

    /// Returns `[epsilon, a, n, m]` when `PAIR_SUTTON_CHEN` is enabled.
    #[inline]
    pub fn sutton_chen_params(&self) -> Option<[f32; 4]> {
        ((self.meta[0] & PAIR_SUTTON_CHEN) != 0).then_some(self.tersoff_a)
    }

    /// Returns the like-pair embedding strength (`c * epsilon`) when `PAIR_SUTTON_CHEN` is enabled.
    #[inline]
    pub fn sutton_chen_embedding_strength(&self) -> Option<f32> {
        ((self.meta[0] & PAIR_SUTTON_CHEN) != 0).then_some(self.tersoff_b[0])
    }

    /// Returns `(tersoff_a, tersoff_b)` when `PAIR_TERSOFF_SIMPLE` is enabled.
    #[inline]
    pub fn tersoff_params(&self) -> Option<([f32; 4], [f32; 4])> {
        ((self.meta[0] & PAIR_TERSOFF_SIMPLE) != 0).then_some((self.tersoff_a, self.tersoff_b))
    }

    #[inline]
    pub fn lj_shifted_force_cutoff(&self) -> f32 {
        self.harm_gauss[2]
    }

    #[inline]
    pub fn set_lj_shifted_force_cutoff(&mut self, cutoff: f32) {
        self.harm_gauss[2] = cutoff;
    }

    #[inline]
    pub fn yukawa_v_shift(&self) -> f32 {
        self.harm_gauss[3]
    }

    #[inline]
    pub fn set_yukawa_v_shift(&mut self, shift: f32) {
        self.harm_gauss[3] = shift;
    }

    #[inline]
    pub fn mie_norm_c(&self) -> f32 {
        self.gaussian[3]
    }

    #[inline]
    pub fn set_mie_norm_c(&mut self, norm_c: f32) {
        self.gaussian[3] = norm_c;
    }

    #[inline]
    pub fn coordination_cutoff(&self) -> [f32; 2] {
        [self.bond_params[2], self.bond_params[3]]
    }

    #[inline]
    pub fn set_coordination_cutoff(&mut self, cutoff_r: f32, cutoff_d: f32) {
        self.bond_params[2] = cutoff_r;
        self.bond_params[3] = cutoff_d;
    }
}

/// 16-byte Stillinger-Weber 3-body angular triplet entry indexed symmetrically by
/// `(apex, min(arm_a, arm_b), max(arm_a, arm_b))`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SwTripletGpu {
    /// `[epsilon, lambda, cos_theta0, active (0.0 = inactive, 1.0 = active)]`
    pub params: [f32; 4],
}

/// Returns the number of symmetric Stillinger-Weber triplet entries for `num_species` species:
/// `num_species * num_species * (num_species + 1) / 2`.
#[inline]
pub fn sw_triplet_count(num_species: usize) -> usize {
    num_species
        .saturating_mul(num_species)
        .saturating_mul(num_species.saturating_add(1))
        / 2
}

/// Returns the symmetric triplet table index for `(apex, arm_a, arm_b)` with `num_species` species.
#[inline]
pub fn sw_triplet_index(apex: usize, arm_a: usize, arm_b: usize, num_species: usize) -> usize {
    let lo = arm_a.min(arm_b);
    let hi = arm_a.max(arm_b);
    let pair_stride = num_species * (num_species + 1) / 2;
    apex * pair_stride + (hi * (hi + 1)) / 2 + lo
}

/// 176-byte simulation uniform struct (every member is a 16-byte `[u32; 4]` or `[f32; 4]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SimUniformsGpu {
    /// `[nx, ny, nz, total_cells]`
    pub grid_cells: [u32; 4],
    /// `[particle_count, species_count, is_3d (0/1), boundary_mode (0=Periodic,1=SoftWall,2=Reflect)]`
    pub counts: [u32; 4],
    /// `[integrator_mode (0=Verlet,1=Langevin,2=Minimize,3=Fire), thermostat_mode (0=None,1=Berendsen,2=Langevin,3=NoseHoover,4=VelocityRescale), step_index, step_rng_key]`
    pub modes: [u32; 4],
    /// `[brush_mode, sw_enabled, coordination (0/1/2) | 4 if compensated | 8 for magnetic rotation, reaction_count]`
    pub flags: [u32; 4],
    /// `[width, height, depth (0 in 2D), min_cell_size]` (shaders derive per-axis cell widths as `box_size.xyz / grid_cells.xyz`)
    pub box_size: [f32; 4],
    /// `[dt, max_velocity, max_force, langevin_gamma]`
    pub step_params: [f32; 4],
    /// `[target_v2, target_strength, minimize_grid_displacement_cap, barostat_length_factor]`
    pub thermo_params: [f32; 4],
    /// `[wall_sigma, wall_epsilon, cutoff_r, cutoff_d]`
    pub wall_cutoff: [f32; 4],
    /// `[brush_x, brush_y, brush_z, brush_radius]`
    pub brush_pos: [f32; 4],
    /// `[brush_dx, brush_dy, brush_dz, brush_strength]`
    pub brush_dir: [f32; 4],
    /// `[loss, gain, cross, force_tolerance]`: the random part of the velocity rescaling in this
    /// step ([`crate::dynamics::RescaleDraw`]) and the limit for `integrator: fire`
    pub dynamics: [f32; 4],
}

/// 16-byte GPU reduction output: `[sum_v2, sum_ke, sum_pe, sum_virial]`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuStatsOut {
    pub sum_v2: f32,
    pub sum_ke: f32,
    pub sum_pe: f32,
    pub sum_virial: f32,
}

/// 32-byte proximity pair reaction rule.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ReactionRuleGpu {
    /// `[reactant_a, reactant_b, product_a, product_b]`
    pub types: [u32; 4],
    /// `[cutoff, probability, energy_barrier, longest reaction cutoff]`
    pub params: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_lane_and_stride_accessors_round_trip() {
        let mut p = ParticleGpu::default();
        p.set_response_slope(-2.75);
        assert_eq!(p.response_slope(), -2.75);
        assert_eq!(p.meta[3], (-2.75f32).to_bits());

        assert_eq!(AuxParticleGpu::records_per_particle(false), 1);
        assert_eq!(AuxParticleGpu::records_per_particle(true), 3);
        assert_eq!(AuxParticleGpu::wrapped_residual_index(100, 7), 114);
        assert_eq!(AuxParticleGpu::unwrapped_residual_index(100, 7), 115);

        let mut sp = SpeciesGpu::default();
        sp.set_indiv_flags(INDIV_GRAVITY | INDIV_VORTEX);
        assert_eq!(sp.indiv_flags(), INDIV_GRAVITY | INDIV_VORTEX);
        sp.set_electrostatic_self_energy(-1.25);
        assert_eq!(sp.electrostatic_self_energy(), -1.25);
        sp.set_vortex_inward_pull(0.75);
        assert_eq!(sp.vortex_inward_pull(), 0.75);
        sp.set_magnetic_rotation_charge(2.5);
        assert_eq!(sp.magnetic_rotation_charge(), 2.5);

        let mut pair = PairInteractionGpu::default();
        pair.set_sutton_chen(0.015, 3.61, 9.0, 6.0, 0.59);
        assert_eq!(pair.sutton_chen_params(), Some([0.015, 3.61, 9.0, 6.0]));
        assert_eq!(pair.sutton_chen_embedding_strength(), Some(0.59));
        assert_eq!(pair.tersoff_params(), None);
        assert!(pair.validate_flags().is_ok());

        pair.set_lj_shifted_force_cutoff(2.5);
        pair.set_yukawa_v_shift(0.125);
        pair.set_mie_norm_c(4.0);
        pair.set_coordination_cutoff(1.8, 0.2);
        assert_eq!(pair.lj_shifted_force_cutoff(), 2.5);
        assert_eq!(pair.yukawa_v_shift(), 0.125);
        assert_eq!(pair.mie_norm_c(), 4.0);
        assert_eq!(pair.coordination_cutoff(), [1.8, 0.2]);
    }

    #[test]
    fn validate_flags_rejects_tersoff_and_sutton_chen_conflict() {
        let mut pair = PairInteractionGpu::default();
        pair.meta[0] = PAIR_TERSOFF_SIMPLE | PAIR_SUTTON_CHEN;
        assert!(pair.validate_flags().is_err());
    }

    #[test]
    #[should_panic(expected = "PAIR_TERSOFF_SIMPLE")]
    fn packing_sutton_chen_after_tersoff_panics() {
        let mut pair = PairInteractionGpu::default();
        pair.set_tersoff([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
        pair.set_sutton_chen(0.015, 3.61, 9.0, 6.0, 0.59);
    }

    #[test]
    #[should_panic(expected = "PAIR_SUTTON_CHEN")]
    fn packing_tersoff_after_sutton_chen_panics() {
        let mut pair = PairInteractionGpu::default();
        pair.set_sutton_chen(0.015, 3.61, 9.0, 6.0, 0.59);
        pair.set_tersoff([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
    }
}
