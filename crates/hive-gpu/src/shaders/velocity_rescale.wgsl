// Canonical velocity rescaling (Bussi, Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007))
// and removal of the motion of the centre of mass. The random numbers come from the CPU, see
// `hive_core::dynamics`, which also explains the formula.

// #include "common/sim_types.wgsl"
// #include "common/numeric.wgsl"

struct ExchangeStateGpu {
    booked: vec4<f32>, // [heat, rest of the heat, drift energy, rest of it]
    change: vec4<f32>, // [factor - 1, velocity of the centre of mass]
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> partial_sums: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> stats_in: vec4<f32>;
@group(0) @binding(4) var<storage, read_write> state: ExchangeStateGpu;

var<workgroup> sums: array<vec4<f32>, 256>;

// The single-precision value itself. A fast-math compiler could otherwise cancel the two sums
// below, whose difference is the rounding error.
fn rounded_f32(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    return bitcast<f32>(select(0u, bits, (bits & 0x7F800000u) != 0u));
}

// Adds `term` to a sum that is kept as a value and its rounding error.
fn book(sum: vec2<f32>, term: f32) -> vec2<f32> {
    let delta = term + sum.y;
    let swap = abs(delta) > abs(sum.x);
    let large = select(sum.x, delta, swap);
    let small = select(delta, sum.x, swap);
    let total = rounded_f32(large + small);
    let added = rounded_f32(total - large);
    return vec2<f32>(total, small - added);
}

// Chooses the factor for the kinetic energy in `stats_in` and books the heat.
@compute @workgroup_size(1, 1, 1)
fn choose_factor() {
    let kinetic = stats_in.y;
    let draw = uniforms.dynamics;
    var delta = 0.0;
    if (is_finite_f32(kinetic) && kinetic > 0.0) {
        delta = max((draw.y / kinetic - draw.x) + draw.z / sqrt(kinetic), -1.0);
        delta = sanitize_f32(delta);
    }
    state.change.x = delta / (1.0 + sqrt(1.0 + delta));
    let heat = book(state.booked.xy, delta * kinetic);
    state.booked.x = heat.x;
    state.booked.y = heat.y;
}

@compute @workgroup_size(64, 1, 1)
fn apply_factor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    var vel = particles[id].vel_inv_mass.xyz;
    if (!is_finite_vec3(vel)) { vel = vec3<f32>(0.0); }
    vel += vel * state.change.x;
    if (uniforms.counts.z == 0u) { vel.z = 0.0; }
    let v_max = max(uniforms.step_params.y, 1e-3);
    particles[id].vel_inv_mass =
        vec4<f32>(clamp_vec3_finite(vel, v_max), particles[id].vel_inv_mass.w);
}

fn add_up(lid: u32) {
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) { sums[lid] = sanitize_vec4(sums[lid] + sums[lid + s]); }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn sum_momentum(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    var term = vec4<f32>(0.0);
    if (gid.x < uniforms.counts.x) {
        let v = particles[gid.x].vel_inv_mass;
        term = sanitize_vec4(vec4<f32>(v.xyz, 1.0) / v.w);
    }
    sums[lid.x] = term;
    add_up(lid.x);
    if (lid.x == 0u) { partial_sums[group.x] = sums[0]; }
}

// Chooses the velocity to take away for the total momentum and mass, and books the energy.
fn choose_drift(total: vec4<f32>) {
    var drift = vec3<f32>(0.0);
    if (total.w > 0.0) { drift = total.xyz / total.w; }
    let gained = dot(drift, 0.5 * total.w * drift - total.xyz);
    let booked = book(state.booked.zw, sanitize_f32(gained));
    state.booked.z = booked.x;
    state.booked.w = booked.y;
    state.change = vec4<f32>(state.change.x, drift);
}

@compute @workgroup_size(256, 1, 1)
fn find_drift(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sum = vec4<f32>(0.0);
    for (var i = lid.x; i < (uniforms.counts.x + 255u) / 256u; i += 256u) {
        sum += partial_sums[i];
    }
    sums[lid.x] = sum;
    add_up(lid.x);
    if (lid.x == 0u) { choose_drift(sums[0]); }
}

// With a neighbor list, list_totals.wgsl has added up the momentum and the mass in `stats_in`.
@compute @workgroup_size(1, 1, 1)
fn find_listed_drift() {
    choose_drift(stats_in);
}

@compute @workgroup_size(64, 1, 1)
fn remove_drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.counts.x) { return; }
    let v = particles[gid.x].vel_inv_mass;
    particles[gid.x].vel_inv_mass = vec4<f32>(v.xyz - state.change.yzw, v.w);
}
