// Forces from the stored neighbor list and the second half of a step. Potentials, external forces
// and the kick are those of forces_and_step.wgsl. The pair terms are added up in exact arithmetic,
// so that the result does not depend on the time of the last build.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/pair_potentials.wgsl"
// #include "common/list_types.wgsl"
// #include "common/exact_sums.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<uniform> params: ListParams;
@group(0) @binding(2) var<uniform> built: BuiltList;
// [1 to finish a step or 0 to evaluate only forces, 0, 0, 0]
@group(0) @binding(3) var<uniform> mode: vec4<u32>;
@group(0) @binding(4) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(5) var<storage, read_write> virial_out: array<f32>;
@group(0) @binding(6) var<storage, read> sites: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> rows: array<u32>;
@group(0) @binding(8) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(9) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(10) var<storage, read> pair_table: array<PairInteractionGpu>;
// What earlier passes found, see common/list_types.wgsl
@group(0) @binding(11) var<storage, read> seeds: array<f32>;

// #include "common/cell_runs.wgsl"

// As in forces_and_step.wgsl
override FIXED_PAIR_FLAGS: u32 = 0xffffffffu;
override POSSIBLE_PAIR_FLAGS: u32 = 0xffffffffu;

struct PairForces {
    force: vec3<f32>,
    energy: f32,
    virial: f32,
};

// Adds up all pairs of particle `id`, whose embedding slope is `slope` in a metal. If its partners
// did not fit in the row, it goes through the cells around its cell at the last build instead. These
// hold every particle in range, since they are at least a cutoff and a skin wide. Both ways pass
// through the same arithmetic below. A function for the walk made this pass 4 % slower on an M2.
fn pair_forces(id: u32, slope: f32) -> PairForces {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let kinds = max(uniforms.counts.y, 1u);
    // The sum over all partners is still capped at maxForce below.
    let max_f = params.reach.z;
    let here = sites[id];
    let kind = site_kind(here);

    var sums = PairSums();
    let capacity = params.shape.x;
    let row = row_start(id, capacity);
    let partners = rows[row];
    let listed = partners <= capacity;
    var cell = vec3<i32>(0);
    if (!listed) { cell = cell_with_id(rows[row + ROW_STRIDE], built.cells.xyz); }

    // What is left of the current stretch of row entries or particles
    var next = select(0u, 1u, listed);
    var end = select(0u, partners + 1u, listed);
    var run = select(0u, CELL_RUNS, listed);
    loop {
        if (next == end) {
            if (run == CELL_RUNS) { break; }
            let span = cell_run(cell, run, built.cells.xyz, uniforms.counts.x, boundary, is_3d);
            next = span.x;
            end = span.y;
            run += 1u;
            continue;
        }
        let stop = min(next + PIECE, end);
        var terms = 0u;
        for (var k = next; k < stop; k += 1u) {
            var j = k;
            if (listed) { j = rows[row + k * ROW_STRIDE]; }
            let there = sites[j];
            let dr = min_image_delta(here.xyz, there.xyz, uniforms.box_size.xyz, boundary, is_3d);
            let dist_sq = dot(dr, dr);
            let other = site_kind(there);
            // A position that is not a number contributes nothing.
            if (other >= kinds || !is_finite_f32(dist_sq)) { continue; }
            let pair_idx = pair_index(kind, other, kinds);
            // No interaction has a cutoff of zero.
            if (dist_sq < 1e-10 || dist_sq >= pair_table[pair_idx].morse.w) { continue; }
            var flags = FIXED_PAIR_FLAGS;
            if (FIXED_PAIR_FLAGS == 0xffffffffu) {
                flags = pair_table[pair_idx].p_meta.x & POSSIBLE_PAIR_FLAGS;
            }
            let r = pair_distance(dist_sq);
            var force = vec3<f32>(0.0);
            var scalars = vec2<f32>(0.0);
            if (use_morse_core(pair_idx, flags, r)) {
                let core = morse_core(pair_idx, dr, r, max_f);
                force = core.xyz;
                scalars = vec2<f32>(0.5 * core.w, 0.5 * dot(dr, core.xyz));
            } else {
                var response = 0.0;
                if ((PAIR_PRECISION & PAIR_PRECISION_METALS) != 0u && (flags & PAIR_SUTTON_CHEN) != 0u) {
                    response = slope + seeds[params.shape.y + j];
                }
                let vf = eval_pairwise(pair_idx, flags, r, vec2<f32>(0.0), response, max_f);
                force = dr * (vf.y / r);
                scalars = vec2<f32>(0.5 * vf.x, 0.5 * r * vf.y);
            }
            add_pair(&sums, force * params.units.x, scalars * params.units.z);
            terms += 1u;
        }
        settle_sums(&sums, terms);
        next = stop;
    }
    let scalars = scalar_units(sums) * params.units.w;
    return PairForces(force_units(sums) * params.units.y, scalars.x, scalars.y);
}

@compute @workgroup_size(64, 1, 1)
fn listed_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    var p = particles[id];
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let max_f = max(params.reach.w, 1e-3);
    let pos_i = p.pos_radius.xyz;
    let vel_i = p.vel_inv_mass.xyz;
    let type_i = p.p_meta.x;

    var total_force = vec3<f32>(0.0);
    var total_pe = 0.0;
    var total_virial = 0.0;
    if (type_i < num_species) {
        var slope = 0.0;
        if ((PAIR_PRECISION & PAIR_PRECISION_METALS) != 0u) {
            slope = seeds[params.shape.y + id];
            // The pressure tensor and saved states expect it in the record of the atom.
            p.p_meta.w = particle_encode_response_slope(slope);
        }
        let pairs = pair_forces(id, slope);
        total_force = pairs.force;
        total_pe = pairs.energy;
        total_virial = pairs.virial;
        if ((PAIR_PRECISION & PAIR_PRECISION_METALS) != 0u) {
            total_pe += embedding_energy(type_i * (num_species + 1u), slope);
        }
        // Energy of the charge with its own neutralizing charge
        if ((PAIR_PRECISION & PAIR_PRECISION_CHARGES) != 0u) { total_pe += species_electrostatic_self_energy(species[type_i]); }
    }
    if ((PAIR_PRECISION & PAIR_PRECISION_RECIPROCAL) != 0u) {
        // The reciprocal part of an Ewald sum
        let at = 4u * id;
        total_force += vec3<f32>(seeds[at], seeds[at + 1u], seeds[at + 2u]);
        total_pe += seeds[at + 3u];
        total_virial += virial_out[id];
    }
// #include "common/external_forces_body.wgsl"

    var force = total_force;
    var vel = vel_i;
    if (mode.x != 0u) {
        let integrator = uniforms.modes.x;
        let dt = uniforms.step_params.x;
        let v_max = max(uniforms.step_params.y, 1e-3);
        let f_max = max_f;
        let inv_mass = p.vel_inv_mass.w;
        let mass = 1.0 / max(inv_mass, 1e-6);
// #include "common/kick_body.wgsl"
        p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    } else {
        force = clamp_vec3_finite(force, max_f);
        // New species parameters can come with another radius or mass.
        if (type_i < uniforms.counts.y) {
            let sp = species[type_i];
            if (sp.convert_meta.z != 0) { p.pos_radius.w = sp.phys.x; }
            if (sp.convert_meta.w != 0) { p.vel_inv_mass.w = sp.phys.z; }
        }
    }
    p.force_pot = vec4<f32>(force, sanitize_f32(total_pe));
    // Writing the changed members alone was slower on an M2 than writing the whole record.
    particles[id] = p;
    virial_out[id] = sanitize_f32(total_virial);
}
