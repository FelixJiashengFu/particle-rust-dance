// Evaluates all 9 pairwise potentials, electrostatics, metals, true 3-body Stillinger-Weber, 5 external forces,
// SoftWall WCA boundaries, and interactive mouse brush; integrates velocities and clamps force/velocity.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/pair_potentials.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> aux_in: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(4) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(6) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(7) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(8) var<storage, read_write> virial_out: array<f32>;

// A homogeneous table can use a pipeline constant instead of loading and
// dispatching every potential for every neighbor. The default is general.
override FIXED_PAIR_FLAGS: u32 = 0xffffffffu;
override POSSIBLE_PAIR_FLAGS: u32 = 0xffffffffu;

struct ForceEvalResult {
    force: vec3<f32>,
    pe: f32,
    virial: f32,
};

fn compute_particle_forces(id: u32, p_i: ParticleGpu, local_i: f32) -> ForceEvalResult {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let nx = max(uniforms.grid_cells.x, 1u);
    let ny = max(uniforms.grid_cells.y, 1u);
    let nz = max(uniforms.grid_cells.z, 1u);
    let max_f = max(uniforms.step_params.z, 1e-3);
    let sw_enabled = uniforms.flags.y != 0u;

    let pos_i = p_i.pos_radius.xyz;
    let vel_i = p_i.vel_inv_mass.xyz;
    let type_i = p_i.p_meta.x;

    let cells = vec3<u32>(nx, ny, nz);
    let cell_i = grid_cell_coord(pos_i, cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(cells, boundary, is_3d);

    // For one species, reject out-of-range pairs before fetching the second
    // cache line of a neighbor (type and other metadata). Out-of-range type
    // IDs on imported frames are still ignored on the surviving pairs.
    var mono_cutoff = 0.0;
    if (num_species == 1u) { mono_cutoff = pair_table[0].morse.w; }

    var total_force = vec3<f32>(0.0, 0.0, 0.0);
    var total_pe = 0.0;
    var total_virial = 0.0;

    // Seed with precomputed 3-body Stillinger-Weber force/PE/virial from `sw_eval_three_body`,
    // and with the reciprocal part of an Ewald sum from `kspace_forces`.
    if (sw_enabled || (PAIR_PRECISION & PAIR_PRECISION_RECIPROCAL) != 0u) {
        let sw_fp = particles_out[id].force_pot;
        total_force = sw_fp.xyz;
        total_pe = sw_fp.w;
        total_virial = particles_out[id].pos_radius.x;
    }

    for (var dz = nr.min_off.z; FIXED_PAIR_FLAGS != 0u && dz <= nr.max_off.z; dz += 1) {
        let ncz = grid_resolve_axis(cell_i.z + dz, nz, boundary);
        if (ncz < 0) { continue; }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell_i.y + dy, ny, boundary);
            if (ncy < 0) { continue; }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell_i.x + dx, nx, boundary);
                if (ncx < 0) { continue; }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), cells);
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var j = start; j < end; j += 1u) {
                    let pj_pos = particles_in[j].pos_radius.xyz;
                    let dr = min_image_delta(pos_i, pj_pos, uniforms.box_size.xyz, boundary, is_3d);
                    let dist_sq = dot(dr, dr);
                    if (dist_sq < 1e-10 || (mono_cutoff > 0.0 && dist_sq >= mono_cutoff)) {
                        continue;
                    }
                    let type_j = particles_in[j].p_meta.x;
                    if (type_i >= num_species || type_j >= num_species) {
                        continue;
                    }
                    let pair_idx = select(type_i * num_species + type_j, 0u, num_species == 1u);
                    var flags = FIXED_PAIR_FLAGS;
                    if (FIXED_PAIR_FLAGS == 0xffffffffu) {
                        flags = pair_table[pair_idx].p_meta.x & POSSIBLE_PAIR_FLAGS;
                    }
                    if (flags == 0u) {
                        continue;
                    }
                    let max_cutoff_sq = pair_table[pair_idx].morse.w;
                    if (num_species != 1u && max_cutoff_sq > 0.0 && dist_sq >= max_cutoff_sq) {
                        continue;
                    }
                    let r = pair_distance(dist_sq);
                    if (use_morse_core(pair_idx, flags, r)) {
                        let core = morse_core(pair_idx, dr, r, max_f);
                        total_force += core.xyz;
                        total_pe += 0.5 * core.w;
                        total_virial += 0.5 * dot(dr, core.xyz);
                        continue;
                    }
                    var z_j = 0.0;
                    var response = 0.0;
                    if ((flags & PAIR_COORDINATION) != 0u) {
                        z_j = aux_in[j].unwrapped_local.w;
                        response = particle_response_slope(p_i) + particle_response_slope(particles_in[j]);
                    }
                    if ((PAIR_PRECISION & PAIR_PRECISION_METALS) != 0u && (flags & PAIR_SUTTON_CHEN) != 0u) {
                        response = particle_response_slope(p_i) + particle_response_slope(particles_in[j]);
                    }
                    let vf = eval_pairwise(pair_idx, flags, r, vec2<f32>(local_i, z_j), response, max_f);
                    let dir = dr / r;
                    total_force += dir * vf.y;
                    total_pe += 0.5 * vf.x;
                    total_virial += 0.5 * r * vf.y;
                }
            }
        }
    }

    if ((PAIR_PRECISION & PAIR_PRECISION_METALS) != 0u && type_i < num_species) {
        total_pe += embedding_energy(type_i * (num_species + 1u), particle_response_slope(p_i));
    }
    // Energy of the charge with its own neutralizing charge.
    if ((PAIR_PRECISION & PAIR_PRECISION_CHARGES) != 0u && type_i < num_species) {
        total_pe += species_electrostatic_self_energy(species[type_i]);
    }

// #include "common/external_forces_body.wgsl"

    return ForceEvalResult(total_force, total_pe, total_virial);
}

@compute @workgroup_size(64, 1, 1)
fn compute_forces_only(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    var p = particles_in[id];
    let type_i = p.p_meta.x;
    if (type_i < uniforms.counts.y) {
        let sp = species[type_i];
        if (sp.convert_meta.z != 0) {
            p.pos_radius.w = sp.phys.x;
        }
        if (sp.convert_meta.w != 0) {
            p.vel_inv_mass.w = sp.phys.z;
        }
    }
    let local_i = aux_in[id].unwrapped_local.w;
    let res = compute_particle_forces(id, p, local_i);

    let f_max = max(uniforms.step_params.z, 1e-3);
    let force = clamp_vec3_finite(res.force, f_max);
    let pe_safe = select(0.0, res.pe, is_finite_f32(res.pe));
    let vir_safe = select(0.0, res.virial, is_finite_f32(res.virial));

    p.force_pot = vec4<f32>(force, pe_safe);
    particles_out[id] = p;
    virial_out[id] = vir_safe;
}

@compute @workgroup_size(64, 1, 1)
fn compute_forces_and_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    var p = particles_in[id];
    let local_i = aux_in[id].unwrapped_local.w;
    let res = compute_particle_forces(id, p, local_i);

    let is_3d = uniforms.counts.z != 0u;
    let integrator = uniforms.modes.x;
    let dt = uniforms.step_params.x;
    let v_max = max(uniforms.step_params.y, 1e-3);
    let f_max = max(uniforms.step_params.z, 1e-3);
    let inv_mass = p.vel_inv_mass.w;
    let mass = 1.0 / max(inv_mass, 1e-6);

    var force = res.force;
    var vel = p.vel_inv_mass.xyz;

// #include "common/kick_body.wgsl"

    let pe_safe = select(0.0, res.pe, is_finite_f32(res.pe));
    let vir_safe = select(0.0, res.virial, is_finite_f32(res.virial));

    p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    p.force_pot = vec4<f32>(force, pe_safe);
    particles_out[id] = p;
    virial_out[id] = vir_safe;
}
