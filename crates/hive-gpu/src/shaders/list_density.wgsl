// First pass over a metal with a neighbor list: finds the electron density around every atom and
// from it the slope of its embedding energy. It does what `compute_metal_density` of
// local_count.wgsl does with the cells, in exact arithmetic.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/tersoff.wgsl"
// #include "common/sutton_chen.wgsl"
// #include "common/list_types.wgsl"
// #include "common/exact_sums.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<uniform> params: ListParams;
@group(0) @binding(2) var<uniform> built: BuiltList;
@group(0) @binding(3) var<storage, read> sites: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rows: array<u32>;
@group(0) @binding(5) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(7) var<storage, read_write> seeds: array<f32>;

// #include "common/cell_runs.wgsl"

// Largest density from one neighbor, as in the CPU engine. For m = 6 it is reached at r = 0.06 a,
// where the force is capped.
const DENSITY_CAP: f32 = 16777216.0; // 2^24
const UNITS_PER_DENSITY: f32 = 0.25;

// Three digits with units of 2^2, 2^-20 and 2^-42. An atom that has hardly left the range of its
// last neighbor has a tiny density, and the force depends on its square root.
fn density_digits(density: f32) -> vec3<u32> {
    let t = min(density, DENSITY_CAP) * UNITS_PER_DENSITY;
    let high = round(t);
    let rest = (t - high) * DIGIT;
    let middle = round(rest);
    return bitcast<vec3<u32>>(vec3<f32>(high, middle, (rest - middle) * DIGIT) + TO_BITS);
}

// Takes off the bit patterns of the last `terms` additions and carries, from the lowest digit up.
fn settle_density(sum: vec3<u32>, terms: u32) -> vec3<u32> {
    let half = i32(1u << (DIGIT_BITS - 1u));
    var digits = bitcast<vec3<i32>>(sum - vec3<u32>(terms * ZERO_BITS));
    let low = (digits.z + half) >> DIGIT_BITS;
    digits.z -= low << DIGIT_BITS;
    digits.y += low;
    let middle = (digits.y + half) >> DIGIT_BITS;
    digits.y -= middle << DIGIT_BITS;
    digits.x += middle;
    return bitcast<vec3<u32>>(digits);
}

// Sum of the densities that all neighbors of an atom contribute. The way through the row, or
// through the cells if the row was too short, is that of `pair_forces` in list_forces.wgsl.
fn density_at(id: u32) -> f32 {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let kinds = max(uniforms.counts.y, 1u);
    let here = sites[id];
    let kind = site_kind(here);
    if (kind >= kinds) { return 0.0; }

    var sum = vec3<u32>(0u);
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
            if (other >= kinds || !is_finite_f32(dist_sq)) { continue; }
            let pair = pair_index(kind, other, kinds);
            if (dist_sq < 1e-10 || dist_sq >= pair_table[pair].morse.w) { continue; }
            if ((pair_table[pair].p_meta.x & PAIR_SUTTON_CHEN) == 0u) { continue; }
            sum += density_digits(metal_density(pair, pair_distance(dist_sq)));
            terms += 1u;
        }
        sum = settle_density(sum, terms);
        next = stop;
    }
    let digits = vec3<f32>(bitcast<vec3<i32>>(sum));
    return ((digits.z / DIGIT + digits.y) / DIGIT + digits.x) / UNITS_PER_DENSITY;
}

@compute @workgroup_size(64, 1, 1)
fn listed_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let density = density_at(id);
    var slope = 0.0;
    // Only a metal atom has a density, so its like pair holds the strength.
    if (density > 0.0) {
        let like_pair = site_kind(sites[id]) * (max(uniforms.counts.y, 1u) + 1u);
        slope = -0.5 * pair_sutton_chen_strength(pair_table[like_pair]) / sqrt(density);
    }
    seeds[params.shape.y + id] = slope;
}
