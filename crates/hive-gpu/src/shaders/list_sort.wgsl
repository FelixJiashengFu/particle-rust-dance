// Sorts the particles into cells for a new neighbor list, like spatial_hash.wgsl. The passes are
// part of every step and return at once unless the list is due. That costs less than an indirect
// dispatch, which wgpu checks with a dispatch of its own.

// #include "common/sim_types.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/list_gate.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<uniform> gate: vec4<u32>;
@group(0) @binding(2) var<storage, read> particles_src: array<ParticleGpu>;
@group(0) @binding(3) var<storage, read> aux_src: array<AuxParticleGpu>;
@group(0) @binding(4) var<storage, read_write> cell_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> cell_cursor: array<atomic<u32>>;
// The particles of every cell as [orig_id, index in particles_src], in no particular order.
@group(0) @binding(7) var<storage, read_write> cell_items: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> particles_dst: array<ParticleGpu>;
@group(0) @binding(9) var<storage, read_write> aux_dst: array<AuxParticleGpu>;

fn cell_of(id: u32) -> u32 {
    let cells = max(uniforms.grid_cells.xyz, vec3<u32>(1u));
    let coord = grid_cell_coord(particles_src[id].pos_radius.xyz, cells, uniforms.box_size.xyz,
        uniforms.counts.w, uniforms.counts.z != 0u);
    return grid_cell_id(coord, cells);
}

@compute @workgroup_size(64, 1, 1)
fn empty_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (list_is_kept() || gid.x >= uniforms.grid_cells.w) { return; }
    atomicStore(&cell_counts[gid.x], 0u);
    atomicStore(&cell_cursor[gid.x], 0u);
}

@compute @workgroup_size(64, 1, 1)
fn count_members(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (list_is_kept() || gid.x >= uniforms.counts.x) { return; }
    atomicAdd(&cell_counts[cell_of(gid.x)], 1u);
}

@compute @workgroup_size(64, 1, 1)
fn collect_members(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (list_is_kept() || id >= uniforms.counts.x) { return; }
    let cid = cell_of(id);
    let slot = cell_offsets[cid] + atomicAdd(&cell_cursor[cid], 1u);
    if (slot < uniforms.counts.x) {
        cell_items[slot] = vec2<u32>(particles_src[id].p_meta.y, id);
    }
}

// The order inside a cell has no influence on the forces. Reactions and the pressure tensor go
// through the pairs in storage order, and it must not depend on earlier builds.
@compute @workgroup_size(64, 1, 1)
fn sort_members(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (list_is_kept() || id >= uniforms.counts.x) { return; }
    let orig_id = particles_src[id].p_meta.y;
    let cid = cell_of(id);
    let start = cell_offsets[cid];
    let end = min(start + atomicLoad(&cell_counts[cid]), uniforms.counts.x);
    var dst = start;
    for (var slot = start; slot < end; slot += 1u) {
        let item = cell_items[slot];
        // Imported frames can repeat an orig_id.
        if (item.x < orig_id || (item.x == orig_id && item.y < id)) { dst += 1u; }
    }
    if (dst >= uniforms.counts.x) { return; }
    particles_dst[dst] = particles_src[id];
    aux_dst[dst] = aux_src[id];
    if ((uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u) {
        aux_dst[aux_wrapped_residual_index(uniforms.counts.x, dst)] =
            aux_src[aux_wrapped_residual_index(uniforms.counts.x, id)];
        aux_dst[aux_unwrapped_residual_index(uniforms.counts.x, dst)] =
            aux_src[aux_unwrapped_residual_index(uniforms.counts.x, id)];
    }
}
