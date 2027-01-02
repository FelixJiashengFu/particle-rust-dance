mod coordination;
mod metals;
mod pair_table;
mod switching;

use std::collections::BTreeMap;

use crate::fire::FireSettings;
use crate::gpu_types::{
    ReactionRuleGpu, SimUniformsGpu, SpeciesGpu, SwTripletGpu, COORD_MODE_CONSERVATIVE,
    COORD_MODE_NONE, COORD_MODE_SIMPLE, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP,
    INDIV_MAGNETIC, INDIV_VORTEX, SIM_FLAG_COMPENSATED_DRIFT, SIM_FLAG_MAGNETIC_ROTATION,
};
use crate::potentials::step_rng_key;

use super::reflection::{get_param_any, normalize_ident};
use super::schema::{ForceKind, SimulationConfig};
use super::MAX_SPECIES_COUNT;

impl SimulationConfig {
    /// Counts reactions whose reactant and product species all resolve, matching `to_gpu_reactions().len()`.
    pub fn gpu_reaction_count(&self) -> usize {
        self.reactions
            .iter()
            .filter(|r| {
                self.species_index(&r.reactants[0]).is_some()
                    && self.species_index(&r.reactants[1]).is_some()
                    && self.species_index(&r.products[0]).is_some()
                    && self.species_index(&r.products[1]).is_some()
            })
            .count()
    }

    pub fn to_gpu_uniforms(&self, step_index: u64, rng_seed: u32) -> SimUniformsGpu {
        // Shaders derive exact per-axis widths from `box_size.xyz / grid_cells.xyz`; the scalar
        // slot carries the narrowest one.
        let (cell_size, cells) = self.effective_grid();
        let grid_size = if self.simulation.three_dimensions {
            cell_size[0].min(cell_size[1]).min(cell_size[2])
        } else {
            cell_size[0].min(cell_size[1])
        };
        let total_cells = cells[0].saturating_mul(cells[1]).saturating_mul(cells[2]);
        let box_arr = self
            .simulation
            .size
            .as_array(self.simulation.three_dimensions);
        SimUniformsGpu {
            grid_cells: [cells[0], cells[1], cells[2], total_cells],
            counts: [
                self.simulation.count,
                self.particles.len() as u32,
                u32::from(self.simulation.three_dimensions),
                self.simulation.boundary.to_u32(),
            ],
            modes: [
                self.simulation.integrator.to_u32(),
                self.simulation.thermostat.to_u32(),
                step_index as u32,
                step_rng_key(rng_seed, step_index),
            ],
            flags: [
                0, // brush_mode
                u32::from(self.has_stillinger_weber()),
                {
                    let mut sim_flags = if self.has_conservative_tersoff() {
                        COORD_MODE_CONSERVATIVE
                    } else if self.requires_local_count() {
                        COORD_MODE_SIMPLE
                    } else {
                        COORD_MODE_NONE
                    };
                    if self.simulation.compensated_drift {
                        sim_flags |= SIM_FLAG_COMPENSATED_DRIFT;
                    }
                    if self.simulation.magnetic_rotation {
                        sim_flags |= SIM_FLAG_MAGNETIC_ROTATION;
                    }
                    sim_flags
                },
                self.gpu_reaction_count() as u32,
            ],
            box_size: [box_arr[0], box_arr[1], box_arr[2], grid_size],
            step_params: [
                self.simulation.dt,
                self.simulation.max_velocity,
                self.simulation.max_force.max(1e-3),
                self.simulation.langevin_gamma,
            ],
            thermo_params: [
                self.simulation.target_velocity,
                self.simulation.target_velocity_strength,
                self.simulation.min_grid_size * 0.25,
                100.0,
            ],
            wall_cutoff: [
                self.simulation.wall_sigma,
                self.simulation.wall_epsilon,
                self.simulation.cutoff_r,
                self.simulation.cutoff_d,
            ],
            dynamics: [0.0, 0.0, 0.0, FireSettings::of(self).tolerance],
            ..Default::default()
        }
    }

    /// Per-field update flags shared by both engines for a change of live parameters.
    pub fn pack_override_species(&self, effective: &SimulationConfig) -> Vec<SpeciesGpu> {
        // Uploaded frames can carry their own mass and radius. Preserve each cached
        // field until an override actually changes that field for this species.
        let mut species = effective.to_gpu_species();
        for ((packed, old), new) in species
            .iter_mut()
            .zip(&self.particles)
            .zip(&effective.particles)
        {
            packed.convert_meta[2] = i32::from(old.def.radius != new.def.radius);
            packed.convert_meta[3] = i32::from(old.def.mass != new.def.mass);
        }
        species
    }

    pub fn to_gpu_species(&self) -> Vec<SpeciesGpu> {
        let box_arr = self
            .simulation
            .size
            .as_array(self.simulation.three_dimensions);
        self.particles
            .iter()
            .enumerate()
            .map(|(idx, sp)| {
                let mass = sp.def.mass.max(1e-4);
                let (conv_type, conv_chance) = sp
                    .def
                    .convert_to
                    .as_ref()
                    .map(|c| {
                        (
                            self.species_index(&c.target_type).map_or(-1, |i| i as i32),
                            c.chance.clamp(0.0, 1.0),
                        )
                    })
                    .unwrap_or((-1, 0.0));

                let mut indiv_flags = 0u32;
                let mut grav = [0.0f32; 4];
                let mut elec = [0.0f32; 4];
                let mut mag = [0.0f32; 4];
                let mut vortex = [box_arr[0] * 0.5, box_arr[1] * 0.5, box_arr[2] * 0.5, 0.0];
                let mut trap = [box_arr[0] * 0.5, box_arr[1] * 0.5, box_arr[2] * 0.5, 0.0];

                for rule in &self.individual {
                    let applies = match &rule.target {
                        None => true,
                        Some(t) => t == &sp.name || self.species_index(t) == Some(idx),
                    };
                    if !applies {
                        continue;
                    }
                    let p = &rule.params;
                    match rule.kind {
                        ForceKind::Gravity => {
                            indiv_flags |= INDIV_GRAVITY;
                            add_vec3(&mut grav, extract_gravity_vec(p));
                        }
                        ForceKind::ElectricField => {
                            indiv_flags |= INDIV_ELECTRIC;
                            add_vec3(&mut elec, extract_vec3(p, "ex", "ey", "ez", "e"));
                        }
                        ForceKind::MagneticField => {
                            indiv_flags |= INDIV_MAGNETIC;
                            add_vec3(&mut mag, extract_vec3(p, "bx", "by", "bz", "b"));
                        }
                        ForceKind::Vortex => {
                            indiv_flags |= INDIV_VORTEX;
                            let c = extract_center(p, box_arr);
                            let s = get_param_any(p, &["strength", "omega", "force"], 1.0);
                            vortex = [c[0], c[1], c[2], s];
                            grav[3] += get_param_any(p, &["inward", "pull"], 0.0);
                        }
                        ForceKind::HarmonicTrap => {
                            indiv_flags |= INDIV_HARMONIC_TRAP;
                            let c = extract_center(p, box_arr);
                            let k = get_param_any(p, &["k", "stiffness", "strength"], 1.0);
                            trap = [c[0], c[1], c[2], k];
                        }
                        _ => {}
                    }
                }

                let mut species = SpeciesGpu {
                    color: sp.def.color_rgba(),
                    phys: [sp.def.radius, mass, 1.0 / mass, sp.def.charge],
                    convert_meta: [conv_type, 0, 0, 0],
                    convert_params: [conv_chance, 0.0, 0.0, 0.0],
                    gravity_vec: grav,
                    electric_vec: elec,
                    magnetic_vec: mag,
                    vortex_params: vortex,
                    trap_params: trap,
                };
                if self.simulation.magnetic_rotation && indiv_flags & INDIV_MAGNETIC != 0 {
                    // Keep v×B out of the cached position kick. The rotation
                    // uses the same effective charge as the legacy force.
                    indiv_flags &= !INDIV_MAGNETIC;
                    species.set_magnetic_rotation_charge(if sp.def.charge.abs() > 1e-6 {
                        sp.def.charge
                    } else {
                        1.0
                    });
                    if !self.simulation.three_dimensions {
                        species.magnetic_vec[0] = 0.0;
                        species.magnetic_vec[1] = 0.0;
                    }
                }
                species.set_indiv_flags(indiv_flags);
                species
            })
            .collect()
    }

    pub fn to_gpu_sw_triplets(&self) -> Vec<SwTripletGpu> {
        self.try_to_gpu_sw_triplets()
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Builds the symmetric `n * n * (n + 1) / 2` Stillinger-Weber 3-body angular triplet table
    /// indexed by `(apex, min(arm_a, arm_b), max(arm_a, arm_b))`.
    /// Returns an empty table for pairwise-only models to avoid cubic storage.
    pub fn try_to_gpu_sw_triplets(&self) -> anyhow::Result<Vec<SwTripletGpu>> {
        let n = self.particles.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "Species count ({n}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT})."
            );
        }
        if !self.has_stillinger_weber() {
            return Ok(Vec::new());
        }
        let arm_pairs = n
            .checked_mul(n.checked_add(1).ok_or_else(|| {
                anyhow::anyhow!("SW triplet table size overflow for {n} species.")
            })?)
            .ok_or_else(|| anyhow::anyhow!("SW triplet table size overflow for {n} species."))?
            / 2;
        let total = n
            .checked_mul(arm_pairs)
            .ok_or_else(|| anyhow::anyhow!("SW triplet table size overflow for {n} species."))?;
        let mut table = Vec::new();
        table.try_reserve_exact(total).map_err(|e| {
            anyhow::anyhow!(
                "Failed to allocate SW triplet table for {n} species ({total} entries): {e}"
            )
        })?;
        table.resize(total, SwTripletGpu::default());

        super::sw_pack::pack_stillinger_weber_triplets(self, &mut table, n);

        Ok(table)
    }

    pub fn to_gpu_reactions(&self) -> Vec<ReactionRuleGpu> {
        let mut rules: Vec<_> = self
            .reactions
            .iter()
            .filter_map(|r| {
                let ra = self.species_index(&r.reactants[0])? as u32;
                let rb = self.species_index(&r.reactants[1])? as u32;
                let pa = self.species_index(&r.products[0])? as u32;
                let pb = self.species_index(&r.products[1])? as u32;
                Some(ReactionRuleGpu {
                    types: [ra, rb, pa, pb],
                    params: [
                        r.cutoff,
                        r.probability.clamp(0.0, 1.0),
                        r.energy_barrier,
                        0.0,
                    ],
                })
            })
            .collect();
        // The two engines search the same neighborhood, even when a reaction reaches
        // farther than the pair forces. The live cell widths may change with the box.
        let longest = rules.iter().map(|r| r.params[0]).fold(0.0, f32::max);
        for rule in &mut rules {
            rule.params[3] = longest;
        }
        rules
    }
}

fn add_vec3(dst: &mut [f32; 4], src: [f32; 3]) {
    dst[0] += src[0];
    dst[1] += src[1];
    dst[2] += src[2];
}

fn extract_gravity_vec(params: &BTreeMap<String, f32>) -> [f32; 3] {
    let has_xyz = params
        .keys()
        .any(|k| matches!(k.as_str(), "fx" | "fy" | "fz" | "gx" | "gy" | "gz"));
    if has_xyz {
        [
            get_param_any(params, &["fx", "gx"], 0.0),
            get_param_any(params, &["fy", "gy", "force"], 0.0),
            get_param_any(params, &["fz", "gz"], 0.0),
        ]
    } else {
        // Matches 0ffz/particle-hive ConstantForce: scalar `force` acts along Y.
        [0.0, get_param_any(params, &["force", "g"], -0.05), 0.0]
    }
}

fn extract_vec3(
    params: &BTreeMap<String, f32>,
    kx: &str,
    ky: &str,
    kz: &str,
    scalar_k: &str,
) -> [f32; 3] {
    let has_components = params.keys().any(|k| {
        let nk = normalize_ident(k);
        nk == kx || nk == ky || nk == kz
    });
    if has_components {
        [
            get_param_any(params, &[kx], 0.0),
            get_param_any(params, &[ky], 0.0),
            get_param_any(params, &[kz], 0.0),
        ]
    } else {
        [
            0.0,
            get_param_any(params, &[scalar_k, "strength", "force"], 0.0),
            0.0,
        ]
    }
}

fn extract_center(params: &BTreeMap<String, f32>, box_arr: [f32; 3]) -> [f32; 3] {
    [
        get_param_any(params, &["cx", "x"], box_arr[0] * 0.5),
        get_param_any(params, &["cy", "y"], box_arr[1] * 0.5),
        get_param_any(params, &["cz", "z"], box_arr[2] * 0.5),
    ]
}
