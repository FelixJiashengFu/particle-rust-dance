// First half of a step while a neighbor list is in use: the drift of verlet_half.wgsl, followed by
// the check whether the list still holds every pair in range.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/list_types.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(4) var<uniform> params: ListParams;
@group(0) @binding(5) var<uniform> built: BuiltList;
@group(0) @binding(6) var<storage, read_write> sites: array<vec4<f32>>;
// Positions at the last build
@group(0) @binding(7) var<storage, read> anchors: array<vec4<f32>>;
// The step in which the list must be built anew
@group(0) @binding(8) var<storage, read_write> wanted: atomic<u32>;

// #include "common/drift.wgsl"

// Writes the compact position of a particle and asks for a new list if it strayed too far.
//
// The list holds all pairs within a cutoff r plus the skin at the time of the build. After a
// volume move the anchors follow the box. A list radius s*(r + skin) in the new box covers the
// cutoff as long as no particle strayed from its scaled anchor by more than half of what is left.
// This is NeighborList::follow of the CPU engine.
fn follow_particle(id: u32, position: vec3<f32>, kind: u32) {
    sites[id] = make_site(position, kind);

    let is_3d = uniforms.counts.z != 0u;
    let edges = uniforms.box_size.xyz;
    let same = edges == built.edges.xyz;
    let scale = select(edges / max(built.edges.xyz, vec3<f32>(1e-3)), vec3<f32>(1.0), same);
    let shrink = min(min(scale.x, scale.y), select(scale.x, scale.z, is_3d));
    let skin = params.reach.x;
    let range = params.reach.y;
    // Coordinates are rounded to the spacing of single precision near the far edge.
    let rounding = 16.0 * 1.1920929e-7 * max(edges.x, max(edges.y, edges.z));
    let spare = min(skin * shrink, shrink * (range + skin) - range);
    let limit = 0.5 * spare - rounding;

    let away = min_image_delta(position, anchors[id].xyz * scale, edges, uniforms.counts.w, is_3d);
    let away_sq = dot(away, away);
    if (limit <= 0.0 || !is_finite_f32(away_sq) || away_sq > limit * limit) {
        atomicStore(&wanted, uniforms.modes.z);
    }
}

@compute @workgroup_size(64, 1, 1)
fn listed_drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
// #include "common/drift_body.wgsl"
    follow_particle(id, p.pos_radius.xyz, p.p_meta.x);
}

// After positions or species have changed in another way than by a drift.
@compute @workgroup_size(64, 1, 1)
fn follow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    follow_particle(id, particles[id].pos_radius.xyz, particles[id].p_meta.x);
}
