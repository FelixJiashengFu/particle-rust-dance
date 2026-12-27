// Contiguous stretches of particles that cover a cell and the cells around it. The particles are
// stored cell by cell with x running fastest, so that three cells in x are one stretch, or two
// across a periodic face. The including shader declares `cell_offsets`.
// #include "common/grid_neighbors.wgsl"

const CELL_RUNS: u32 = 18u;

// Coordinates of the cell with the number `id`, the inverse of grid_cell_id.
fn cell_with_id(id: u32, cells: vec3<u32>) -> vec3<i32> {
    return vec3<i32>(vec3<u32>(id % cells.x, (id / cells.x) % cells.y, id / (cells.x * cells.y)));
}

// `[first, end)` of stretch `run` out of CELL_RUNS, empty where there is none.
fn cell_run(cell: vec3<i32>, run: u32, cells: vec3<u32>, count: u32, boundary: u32, is_3d: bool) -> vec2<u32> {
    let nr = grid_neighbor_range(cells, boundary, is_3d);
    let step = vec2<i32>(i32((run / 2u) % 3u), i32(run / 6u));
    let offset = nr.min_off.yz + step;
    if (any(offset > nr.max_off.yz)) { return vec2<u32>(0u); }
    let y = grid_resolve_axis(cell.y + offset.x, cells.y, boundary);
    let z = grid_resolve_axis(cell.z + offset.y, cells.z, boundary);
    if (y < 0 || z < 0) { return vec2<u32>(0u); }

    let last = i32(cells.x) - 1;
    var x = vec2<i32>(max(cell.x - 1, 0), min(cell.x + 1, last));
    if (boundary == 0u && cells.x < 3u) { x = vec2<i32>(0, last); }
    if ((run & 1u) == 1u) {
        // The part beyond a periodic face. With fewer than three cells the first part has it all.
        if (boundary != 0u || cells.x < 3u) { return vec2<u32>(0u); }
        if (cell.x == 0) {
            x = vec2<i32>(last, last);
        } else if (cell.x == last) {
            x = vec2<i32>(0, 0);
        } else {
            return vec2<u32>(0u);
        }
    }
    let first = grid_cell_id(vec3<i32>(x.x, y, z), cells);
    let next = grid_cell_id(vec3<i32>(x.y, y, z), cells) + 1u;
    var end = count;
    if (next < cells.x * cells.y * cells.z) { end = cell_offsets[next]; }
    return vec2<u32>(cell_offsets[first], end);
}
