// Smooth coordination number (local_count) computed over 3^d neighbor cells (MIC-aware).
// Dispatched for bond-order forces or Neighbors coloring.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/tersoff.wgsl"

// Same 64-byte stride as ParticleGpu. Separate scalars for type_id and
// response keep reads of a neighbor's type disjoint from its dE/dz write.
struct CoordinationParticle {
    pos_radius: vec4<f32>,
    vel_inv_mass: vec4<f32>,
    force_pot: vec4<f32>,
    type_id: u32,
    orig_id: u32,
    cluster_id: u32,
    response: f32,
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<CoordinationParticle>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(5) var<storage, read> pair_table: array<PairInteractionGpu>;

// z < 0 asks for the count. Once z is known, a second traversal evaluates
// the derivative of the directed site energy with respect to this count.
fn environment_sum(id: u32, z: f32) -> f32 {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let grid_cells = vec3<u32>(
        max(uniforms.grid_cells.x, 1u),
        max(uniforms.grid_cells.y, 1u),
        max(uniforms.grid_cells.z, 1u),
    );

    let cutoff_r = uniforms.wall_cutoff.z;
    let cutoff_d = uniforms.wall_cutoff.w;

    let pos_i = particles[id].pos_radius.xyz;
    let kind = particles[id].type_id;
    let species_count = uniforms.counts.y;
    let cell = grid_cell_coord(pos_i, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);

    var count_acc = 0.0;

    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) {
            continue;
        }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell.y + dy, grid_cells.y, boundary);
            if (ncy < 0) {
                continue;
            }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell.x + dx, grid_cells.x, boundary);
                if (ncx < 0) {
                    continue;
                }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let start = cell_offsets[cid];
                let cnt = cell_counts[cid];
                let end = start + cnt;
                for (var j = start; j < end; j += 1u) {
                    if (j == id) {
                        continue;
                    }
                    let dr = min_image_delta(pos_i, particles[j].pos_radius.xyz, uniforms.box_size.xyz, boundary, is_3d);
                    let d2 = dot(dr, dr);
                    if (d2 < 1e-10) {
                        continue;
                    }
                    let r = pair_distance(d2);
                    if (z < 0.0) {
                        count_acc += tersoff_fc(r, cutoff_r, cutoff_d);
                    } else {
                        let other = particles[j].type_id;
                        if (kind >= species_count || other >= species_count) { continue; }
                        let pair = kind * species_count + other;
                        if ((pair_table[pair].p_meta.x & PAIR_TERSOFF_SIMPLE) == 0u) { continue; }
                        let ta = pair_table[pair].tersoff_a;
                        let tb = pair_table[pair].tersoff_b;
                        let weight = tersoff_fc(r, tb.z, tb.w);
                        if (weight > 0.0) {
                            let db = coordination_order(z, tb.x, tb.y).y;
                            count_acc -= 0.5 * weight * ta.y * coordination_decay(ta.w, r) * db;
                        }
                    }
                }
            }
        }
    }

    return count_acc;
}

@compute @workgroup_size(64, 1, 1)
fn compute_local_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let z = environment_sum(id, -1.0);
    aux[id].unwrapped_local.w = z;
    if ((uniforms.flags.z & 3u) == 2u) {
        particles[id].response = environment_sum(id, z);
    }
}
