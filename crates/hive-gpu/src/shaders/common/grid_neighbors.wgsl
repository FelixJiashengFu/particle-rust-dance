// Shared 2D and 3D spatial-hash cell coordinate, neighbor-range, and MIC displacement helpers.
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"

struct NeighborRange {
    min_off: vec3<i32>,
    max_off: vec3<i32>,
};

// Wraps a periodic coordinate into [0, size), matching the CPU's `wrap_coord`.
fn grid_wrap_coord(x: f32, size: f32) -> f32 {
    let s = max(size, 1e-3);
    // GPU division can put an exact box multiple just below an integer.
    // Reduce about the nearest multiple before choosing the periodic image.
    let centered = x - round(x / s) * s;
    let w = select(centered, centered + s, centered < 0.0);
    return clamp(w, 0.0, max(s - 1e-6, 0.0));
}

// Bins `pos` into uniform per-axis cells of width `box_size / grid_cells` (the cell counts come
// from `floor()`, so there is no narrow last cell), wrapping periodic coordinates first; this is
// exactly the CPU's `pos_to_cell_coords` and the spatial-hash scatter.
fn grid_cell_coord(
    pos: vec3<f32>,
    grid_cells: vec3<u32>,
    box_size: vec3<f32>,
    boundary: u32,
    is_3d: bool,
) -> vec3<i32> {
    let bx = max(box_size.x, 1e-3);
    let by = max(box_size.y, 1e-3);
    let bz = select(1.0, max(box_size.z, 1e-3), is_3d);
    var p = pos;
    if (boundary == 0u) {
        p.x = grid_wrap_coord(p.x, bx);
        p.y = grid_wrap_coord(p.y, by);
        if (is_3d) {
            p.z = grid_wrap_coord(p.z, bz);
        }
    }
    let cell = vec3<f32>(bx, by, bz) / vec3<f32>(max(grid_cells, vec3<u32>(1u)));
    let cx = clamp(i32(floor(p.x / cell.x)), 0, i32(grid_cells.x) - 1);
    let cy = clamp(i32(floor(p.y / cell.y)), 0, i32(grid_cells.y) - 1);
    let cz = select(0, clamp(i32(floor(p.z / cell.z)), 0, i32(grid_cells.z) - 1), is_3d);
    return vec3<i32>(cx, cy, cz);
}

fn grid_neighbor_range(grid_cells: vec3<u32>, boundary: u32, is_3d: bool) -> NeighborRange {
    let dx_min = select(-1, 0, boundary == 0u && grid_cells.x < 3u);
    let dx_max = select(1, i32(grid_cells.x) - 1, boundary == 0u && grid_cells.x < 3u);
    let dy_min = select(-1, 0, boundary == 0u && grid_cells.y < 3u);
    let dy_max = select(1, i32(grid_cells.y) - 1, boundary == 0u && grid_cells.y < 3u);
    let dz_min = select(0, select(-1, 0, boundary == 0u && grid_cells.z < 3u), is_3d);
    let dz_max = select(0, select(1, i32(grid_cells.z) - 1, boundary == 0u && grid_cells.z < 3u), is_3d);
    return NeighborRange(vec3<i32>(dx_min, dy_min, dz_min), vec3<i32>(dx_max, dy_max, dz_max));
}

// Only used with a cell and the adjacent offsets from grid_neighbor_range.
// The resulting coordinate is in [-1, n], so no integer remainder is needed.
fn grid_resolve_axis(coord: i32, axis_cells: u32, boundary: u32) -> i32 {
    let n = i32(axis_cells);
    if (boundary == 0u) {
        return select(select(coord, 0, coord == n), n - 1, coord < 0);
    }
    if (coord < 0 || coord >= n) {
        return -1;
    }
    return coord;
}

fn grid_cell_id(nc: vec3<i32>, grid_cells: vec3<u32>) -> u32 {
    return (u32(nc.z) * grid_cells.y + u32(nc.y)) * grid_cells.x + u32(nc.x);
}

// Select at pipeline creation so legacy distances keep their original
// rounding and no per-neighbor mode check is needed in either mode.
// Bit 0 protects small periodic gaps. Bit 1 refines coordination distances. Bit 2 enables the
// pair term of the electrostatics, and bit 3 their reciprocal part from kspace.wgsl. Bit 4
// compiles the Sutton-Chen potential in, so that other models keep their code.
override PAIR_PRECISION: u32 = 0u;

fn min_image_delta(a: vec3<f32>, b: vec3<f32>, box_size: vec3<f32>, boundary: u32, is_3d: bool) -> vec3<f32> {
    var dr = a - b;
    if (!is_3d) {
        dr.z = 0.0;
    }
    if (boundary == 0u) {
        let bx = max(box_size.x, 1e-3);
        let by = max(box_size.y, 1e-3);
        if ((PAIR_PRECISION & PAIR_PRECISION_IMAGES) != 0u) {
            let edges = vec3<f32>(bx, by, max(box_size.z, 1e-3));
            let shift = round(dr / edges) * edges;
            // Measure the two distances to the face separately. Otherwise
            // a-b discards small offsets long before the image is translated.
            let through_face = (abs(shift) - max(a, b)) + min(a, b);
            let corrected = select(through_face, -through_face, shift > vec3<f32>(0.0));
            return select(dr, corrected, shift != vec3<f32>(0.0));
        }
        dr.x -= round(dr.x / bx) * bx;
        dr.y -= round(dr.y / by) * by;
        if (is_3d) {
            let bz = max(box_size.z, 1e-3);
            dr.z -= round(dr.z / bz) * bz;
        }
    }
    return dr;
}
