// Data of the stored neighbor list, shared by the list_*.wgsl shaders. The layouts are those of
// compute/list_buffers.rs.

struct ListParams {
    // [neighbors that fit in a row, first slope in `seeds`, 0, 0]
    shape: vec4<u32>,
    // [skin, longest cutoff, largest force of one potential, largest force of a particle]
    reach: vec4<f32>,
    // [units per force, force per unit, units per energy, energy per unit], powers of two
    units: vec4<f32>,
};

// Box and cells at the last build. More fields follow for the shader that writes them.
struct BuiltList {
    edges: vec4<f32>,
    cells: vec4<u32>,
};

// `seeds` is what the force pass continues from. It starts with the reciprocal force and energy of
// every particle in an Ewald sum, `[x, y, z, energy]`. The embedding slope of every atom of a metal
// follows after room for all particles. One buffer holds both, because a shader may bind eight.

// `[x, y, z, species]` of a particle in 16 bytes. The species sits in the mantissa of a number
// between one and two, because a driver may flush tiny numbers to zero.
const SITE_ONE: u32 = 0x3f800000u;
const SITE_KIND: u32 = 0xffffu;

fn make_site(position: vec3<f32>, kind: u32) -> vec4<f32> {
    return vec4<f32>(position, bitcast<f32>(SITE_ONE | min(kind, SITE_KIND)));
}

fn site_kind(site: vec4<f32>) -> u32 {
    return bitcast<u32>(site.w) & SITE_KIND;
}

// With one species all lookups in the tables of pairs are the same, and the compiler can take them
// out of the loops over neighbors if it knows. That saves a quarter of the force pass on an M2.
override ONE_SPECIES: bool = false;

fn pair_index(kind: u32, other: u32, species: u32) -> u32 {
    return select(kind * species + other, 0u, ONE_SPECIES);
}

// The rows of 64 particles are interleaved, so that the threads of a workgroup read neighboring
// words. A row starts with the number of neighbors.
const ROW_STRIDE: u32 = 64u;

fn row_start(id: u32, capacity: u32) -> u32 {
    let lane = id % ROW_STRIDE;
    return (id - lane) * (capacity + 1u) + lane;
}
