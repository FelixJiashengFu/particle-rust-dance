// Second part of a new neighbor list, after list_sort.wgsl: puts the sorted particles back in
// place and writes the partners of each into its row.

// #include "common/sim_types.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/list_types.wgsl"
// #include "common/list_gate.wgsl"

struct ListState {
    edges: vec4<f32>,
    cells: vec4<u32>,
    builds: u32,
    // Most partners that any particle had. More than fit in a row are counted as well.
    longest: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<uniform> gate: vec4<u32>;
@group(0) @binding(2) var<uniform> params: ListParams;
@group(0) @binding(3) var<storage, read_write> list_state: ListState;
@group(0) @binding(4) var<storage, read_write> sites: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> sorted: array<ParticleGpu>;
@group(0) @binding(6) var<storage, read> sorted_aux: array<AuxParticleGpu>;
@group(0) @binding(7) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(8) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(9) var<storage, read_write> anchors: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> cell_offsets: array<u32>;
// Squared list radius for every pair of species, zero without an interaction
@group(0) @binding(11) var<storage, read> reach_sq: array<f32>;
@group(0) @binding(12) var<storage, read_write> rows: array<u32>;

// #include "common/cell_runs.wgsl"

@compute @workgroup_size(64, 1, 1)
fn settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (list_is_kept() || id >= uniforms.counts.x) { return; }
    let p = sorted[id];
    particles[id] = p;
    aux[id] = sorted_aux[id];
    if ((uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u) {
        let wrapped_idx = aux_wrapped_residual_index(uniforms.counts.x, id);
        let unwrapped_idx = aux_unwrapped_residual_index(uniforms.counts.x, id);
        aux[wrapped_idx] = sorted_aux[wrapped_idx];
        aux[unwrapped_idx] = sorted_aux[unwrapped_idx];
    }
    let site = make_site(p.pos_radius.xyz, p.p_meta.x);
    sites[id] = site;
    anchors[id] = site;
    if (id == 0u) {
        list_state.edges = uniforms.box_size;
        list_state.cells = uniforms.grid_cells;
        list_state.builds += 1u;
    }
}

fn fill_row(id: u32) {
    let here = sites[id];
    let kind = site_kind(here);
    let species = max(uniforms.counts.y, 1u);
    let cells = max(uniforms.grid_cells.xyz, vec3<u32>(1u));
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let capacity = params.shape.x;
    let row = row_start(id, capacity);
    let cell = grid_cell_coord(here.xyz, cells, uniforms.box_size.xyz, boundary, is_3d);
    var count = 0u;
    // A species that the table does not know has no interactions.
    for (var run = 0u; kind < species && run < CELL_RUNS; run += 1u) {
        let span = cell_run(cell, run, cells, uniforms.counts.x, boundary, is_3d);
        for (var j = span.x; j < span.y; j += 1u) {
            let there = sites[j];
            let other = site_kind(there);
            let dr = min_image_delta(here.xyz, there.xyz, uniforms.box_size.xyz, boundary, is_3d);
            let limit = reach_sq[pair_index(kind, other, species)];
            if (other >= species || dot(dr, dr) >= limit || j == id) { continue; }
            count += 1u;
            if (count <= capacity) { rows[row + count * ROW_STRIDE] = j; }
        }
    }
    rows[row] = count;
    if (count > capacity) {
        // The row is of no use. The forces go through the cells around this one instead.
        rows[row + ROW_STRIDE] = grid_cell_id(cell, cells);
    }
    // Few rows are longer than all before them, so that this hardly ever writes. Do not collect the
    // maximum of the workgroup first: the software renderer of Windows crashed on that barrier.
    if (count > atomicLoad(&list_state.longest)) { atomicMax(&list_state.longest, count); }
}

@compute @workgroup_size(64, 1, 1)
fn fill_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (list_is_kept() || gid.x >= uniforms.counts.x) { return; }
    fill_row(gid.x);
}
