// Totals over all particles for runs with a neighbor list, in exact arithmetic: either `[sum v^2,
// kinetic energy, potential energy, virial]` or the momentum with the mass.

// #include "common/sim_types.wgsl"
// #include "common/numeric.wgsl"

// The lowest unit is 2^-84. Kinetic energies are tiny at the start of heating from rest and in
// models with small units, and the thermostat divides by them.
const DIGITS: u32 = 6u;
// #include "common/exact_totals.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> virial_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_totals: array<Totals>;
@group(0) @binding(4) var<storage, read_write> totals_out: vec4<f32>;

@compute @workgroup_size(256, 1, 1)
fn add_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let id = gid.x;
    if (id < uniforms.counts.x) {
        let v = particles[id].vel_inv_mass;
        let v2 = sanitize_f32(dot(v.xyz, v.xyz));
        let ke = sanitize_f32(0.5 * v2 / v.w);
        let pe = sanitize_f32(particles[id].force_pot.w);
        add_to_group(digits_of(vec4<f32>(v2, ke, pe, sanitize_f32(virial_in[id]))));
    }
    workgroupBarrier();
    if (lane == 0u) { partial_totals[group.x] = group_total(); }
}

// Momentum in the first three lanes and mass in the last one
@compute @workgroup_size(256, 1, 1)
fn add_momenta(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    if (gid.x < uniforms.counts.x) {
        let v = particles[gid.x].vel_inv_mass;
        add_to_group(digits_of(sanitize_vec4(vec4<f32>(v.xyz, 1.0) / v.w)));
    }
    workgroupBarrier();
    if (lane == 0u) { partial_totals[group.x] = group_total(); }
}

@compute @workgroup_size(64, 1, 1)
fn add_partials(@builtin(local_invocation_index) lane: u32) {
    let groups = (uniforms.counts.x + GROUP - 1u) / GROUP;
    var sum = Totals();
    for (var i = lane; i < groups; i += LANES) {
        for (var d = 0u; d < DIGITS; d += 1u) { sum.digits[d] += partial_totals[i].digits[d]; }
    }
    add_to_group(settled(sum));
    workgroupBarrier();
    if (lane == 0u) { totals_out = value_of(group_total()); }
}
