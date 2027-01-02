// Energy minimization with FIRE 2.0 (Guenole et al., Comput. Mater. Sci. 175, 109584 (2020)).
// The rules repeat `FireState::advance` of `hive_core::fire`, where they are explained.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/drift_sums.wgsl"
// #include "common/fire_work.wgsl"

struct FireSearch {
    dt: f32,
    alpha: f32,
    max_force: f32,
    evaluations: u32,
    downhill: u32,
    uphill: u32,
    status: u32,
    unused: u32,
};

struct FireStateGpu {
    search: FireSearch,
    move_by: vec4<f32>, // [keep, push, dt, back]
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read_write> partial_sums: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> state: FireStateGpu;

const DELAY: u32 = 20u;
const GROW: f32 = 1.1;
const SHRINK: f32 = 0.5;
const ALPHA_START: f32 = 0.25;
const ALPHA_SHRINK: f32 = 0.99;
const LONGEST: f32 = 10.0;
const SHORTEST: f32 = 0.02;
const MAX_UPHILL: u32 = 2000u;

const SEARCHING: u32 = 1u;
const CONVERGED: u32 = 2u;
const STUCK: u32 = 3u;

var<workgroup> sums: array<vec4<f32>, 256>;

// Leaves the sums of the first three lanes and the maximum of the last one in `sums[0]`.
fn combine(lid: u32) {
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            let a = sums[lid];
            let b = sums[lid + s];
            sums[lid] = vec4<f32>(a.xyz + b.xyz, max(a.w, b.w));
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn sum_work(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    var term = vec4<f32>(0.0);
    if (gid.x < uniforms.counts.x) {
        term = work_of(particles[gid.x].force_pot.xyz, particles[gid.x].vel_inv_mass.xyz);
    }
    sums[lid.x] = term;
    combine(lid.x);
    if (lid.x == 0u) { partial_sums[group.x] = sums[0]; }
}

fn next_move(totals: vec4<f32>, descends: bool, first: bool) -> vec4<f32> {
    let dt = state.search.dt;
    let alpha = state.search.alpha;
    var ratio = dt;
    if (descends) {
        ratio = sqrt(totals.z / totals.y + 2.0 * dt * (totals.x / totals.y) + dt * dt);
    }
    return vec4<f32>(
        select(0.0, 1.0 - alpha, descends),
        (1.0 - alpha) * dt + alpha * ratio,
        dt,
        select(0.5 * dt, 0.0, descends || first),
    );
}

fn decide(totals: vec4<f32>) {
    // Without a move all particles come to rest where they are.
    state.move_by = vec4<f32>(0.0);
    if (state.search.status == CONVERGED || state.search.status == STUCK) { return; }
    let first = state.search.status != SEARCHING;
    let start_dt = uniforms.step_params.x;
    if (first) {
        state.search = FireSearch(start_dt, ALPHA_START, 0.0, 0u, 0u, 0u, SEARCHING, 0u);
    }
    state.search.evaluations += 1u;
    state.search.max_force = sqrt(totals.w);
    if (state.search.max_force <= uniforms.dynamics.w) {
        state.search.status = CONVERGED;
        return;
    }
    let descends = !first && totals.x > 0.0;
    if (descends) {
        state.search.downhill += 1u;
        state.search.uphill = 0u;
        if (state.search.downhill > DELAY) {
            state.search.dt = min(state.search.dt * GROW, LONGEST * start_dt);
            state.search.alpha *= ALPHA_SHRINK;
        }
    } else {
        state.search.downhill = 0u;
        state.search.uphill += 1u;
        if (state.search.uphill > MAX_UPHILL) {
            state.search.status = STUCK;
            return;
        }
        if (state.search.evaluations >= DELAY) {
            if (state.search.dt * SHRINK >= SHORTEST * start_dt) { state.search.dt *= SHRINK; }
            state.search.alpha = ALPHA_START;
        }
    }
    state.move_by = next_move(totals, descends, first);
}

@compute @workgroup_size(256, 1, 1)
fn plan_step(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sum = vec4<f32>(0.0);
    for (var i = lid.x; i < (uniforms.counts.x + 255u) / 256u; i += 256u) {
        let part = partial_sums[i];
        sum = vec4<f32>(sum.xyz + part.xyz, max(sum.w, part.w));
    }
    sums[lid.x] = sum;
    combine(lid.x);
    if (lid.x == 0u) { decide(sums[0]); }
}

// With a neighbor list, list_fire.wgsl has added up everything already.
@compute @workgroup_size(1, 1, 1)
fn plan_listed_step() {
    decide(partial_sums[0]);
}

struct Place {
    position: vec3<f32>,
    velocity: vec3<f32>,
    unwrapped: vec3<f32>,
};

// Position, velocity and rounding error along one axis after the boundary has been applied
fn bounded(x: f32, velocity: f32, error: f32, edge: f32) -> vec3<f32> {
    let boundary = uniforms.counts.w;
    if (boundary == 0u && (uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u) {
        let wrapped = wrap_drift(x, edge, error);
        return vec3<f32>(wrapped.x, velocity, wrapped.y);
    }
    if (boundary == 0u) { return vec3<f32>(grid_wrap_coord(x, edge), velocity, error); }
    if (boundary == 2u) { return vec3<f32>(reflect_axis(x, velocity, edge), error); }
    let far = max(edge - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS);
    return vec3<f32>(clamp(x, SOFT_WALL_CLAMP_EPS, far), velocity, error);
}

// Moves a particle by `shift` and applies the boundary, as `verlet_half.wgsl` does.
fn place(id: u32, old: vec3<f32>, shift: vec3<f32>, velocity: vec3<f32>) -> Place {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let compensated = (uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u;
    let wrapped_idx = aux_wrapped_residual_index(uniforms.counts.x, id);
    let unwrapped_idx = aux_unwrapped_residual_index(uniforms.counts.x, id);
    var pos = old + shift;
    var unwrapped = aux[id].unwrapped_local.xyz + shift;
    var error = vec3<f32>(0.0);
    var continuous_error = vec3<f32>(0.0);
    if (compensated) {
        let x = add_drift(old, shift, aux[wrapped_idx].unwrapped_local.xyz);
        let u = add_drift(
            aux[id].unwrapped_local.xyz, shift, aux[unwrapped_idx].unwrapped_local.xyz);
        pos = x.value;
        error = x.error;
        unwrapped = u.value;
        continuous_error = u.error;
    }
    let predicted = pos;
    let edges = max(uniforms.box_size.xyz, vec3<f32>(1e-3));
    let x = bounded(pos.x, velocity.x, error.x, edges.x);
    let y = bounded(pos.y, velocity.y, error.y, edges.y);
    var z = vec3<f32>(0.0, velocity.z, error.z);
    if (is_3d) { z = bounded(pos.z, velocity.z, error.z, edges.z); }
    pos = vec3<f32>(x.x, y.x, z.x);
    let vel = vec3<f32>(x.y, y.y, z.y);
    error = vec3<f32>(x.z, y.z, z.z);
    if (boundary != 0u) { unwrapped = pos; }
    if (!is_3d) { unwrapped.z = 0.0; }
    if (compensated) {
        if (boundary != 0u) {
            error = select(error, vec3<f32>(0.0), predicted != pos);
            continuous_error = error;
        }
        aux[wrapped_idx].unwrapped_local = vec4<f32>(error, 0.0);
        aux[unwrapped_idx].unwrapped_local = vec4<f32>(continuous_error, 0.0);
    }
    return Place(pos, vel, unwrapped);
}

@compute @workgroup_size(64, 1, 1)
fn take_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let step = state.move_by;
    let p = particles[id];
    let old_vel = finite_or_zero(p.vel_inv_mass.xyz);
    var vel = old_vel * step.x + finite_or_zero(p.force_pot.xyz) * step.y;
    var shift = vel * step.z;
    let v_max = max(uniforms.step_params.y, 1e-3);
    let max_step = min(v_max * uniforms.step_params.x, uniforms.thermo_params.z);
    let capped = clamp_vec3_finite(shift, max_step);
    if (any(capped != shift)) {
        // The next step then knows the speed that was used.
        vel = capped / step.z;
        shift = capped;
    }
    shift -= old_vel * step.w;
    if (uniforms.counts.z == 0u) {
        vel.z = 0.0;
        shift.z = 0.0;
    }
    let to = place(id, p.pos_radius.xyz, shift, vel);
    particles[id].pos_radius = vec4<f32>(to.position, p.pos_radius.w);
    particles[id].vel_inv_mass = vec4<f32>(to.velocity, p.vel_inv_mass.w);
    aux[id].unwrapped_local = vec4<f32>(to.unwrapped, aux[id].unwrapped_local.w);
}
