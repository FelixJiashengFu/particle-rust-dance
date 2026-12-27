// The sums of `sum_work` in fire.wgsl for runs with a neighbor list, in exact arithmetic. The
// planning of the step in fire.wgsl reads the result.

// #include "common/sim_types.wgsl"
// #include "common/fire_work.wgsl"

// The lowest unit is 2^-84. Squares of forces and speeds become tiny near the end of a search, and
// the sign of the power decides about every step.
const DIGITS: u32 = 6u;
// #include "common/exact_totals.wgsl"

struct PartialWork {
    totals: Totals,
    // Bits of the largest squared force. For numbers above zero they are in the same order.
    largest: u32,
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> partial_work: array<PartialWork>;
@group(0) @binding(3) var<storage, read_write> work_out: vec4<f32>;

var<workgroup> group_largest: atomic<u32>;

@compute @workgroup_size(256, 1, 1)
fn add_work(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    if (gid.x < uniforms.counts.x) {
        let work = work_of(particles[gid.x].force_pot.xyz, particles[gid.x].vel_inv_mass.xyz);
        add_to_group(digits_of(vec4<f32>(work.xyz, 0.0)));
        atomicMax(&group_largest, bitcast<u32>(work.w));
    }
    workgroupBarrier();
    if (lane == 0u) {
        partial_work[group.x] = PartialWork(group_total(), atomicLoad(&group_largest));
    }
}

@compute @workgroup_size(64, 1, 1)
fn add_partial_work(@builtin(local_invocation_index) lane: u32) {
    let groups = (uniforms.counts.x + GROUP - 1u) / GROUP;
    var sum = Totals();
    for (var i = lane; i < groups; i += LANES) {
        for (var d = 0u; d < DIGITS; d += 1u) {
            sum.digits[d] += partial_work[i].totals.digits[d];
        }
        atomicMax(&group_largest, partial_work[i].largest);
    }
    add_to_group(settled(sum));
    workgroupBarrier();
    if (lane == 0u) {
        let largest = bitcast<f32>(atomicLoad(&group_largest));
        work_out = vec4<f32>(value_of(group_total()).xyz, largest);
    }
}
