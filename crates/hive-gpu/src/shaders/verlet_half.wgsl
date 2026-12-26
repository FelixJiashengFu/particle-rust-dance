// First half of integration step: Velocity Verlet half-kick + drift,
// Langevin BAOAB (B-A-O-A), or steepest-descent Minimize.
// Updates AuxParticleGpu.unwrapped_local.xyz for MSD across periodic boundaries.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cluster_by_orig: array<i32>;
@group(0) @binding(4) var<storage, read> species: array<SpeciesGpu>;

// Compile out the alternative drift arithmetic on legacy trajectories.
// A dynamic branch can change multiply-add contraction even when never taken.
override EXTENDED_DRIFT: bool = false;

// The implicit midpoint rotation preserves speed in a uniform magnetic field.
// Return the displacement and leave the rotated velocity for the next kick.
fn drift(v: ptr<function, vec3<f32>>, h: f32, inv_mass: f32, kind: u32) -> vec3<f32> {
    let initial = *v;
    if (kind >= uniforms.counts.y) { return h * initial; }
    let field = species[kind].magnetic_vec;
    if (field.w == 0.0) { return h * initial; }
    let t = (field.xyz * field.w) * (0.5 * h * inv_mass);
    let inv_scale = 1.0 / max(1.0, max(abs(t.x), max(abs(t.y), abs(t.z))));
    let axis = t * inv_scale;
    let factor = 2.0 / (inv_scale * inv_scale + dot(axis, axis));
    *v = initial + cross(initial * inv_scale + cross(initial, axis), axis) * factor;
    return (initial + *v) * (0.5 * h);
}

@compute @workgroup_size(64, 1, 1)
fn apply_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let oid = particles[id].p_meta.y;
    if (oid < arrayLength(&cluster_by_orig)) {
        let cid = cluster_by_orig[oid];
        particles[id].p_meta.z = select(u32(cid), 0xFFFFFFFFu, cid < 0);
    } else {
        particles[id].p_meta.z = 0xFFFFFFFFu;
    }
}

fn reflect_axis(position: f32, velocity: f32, size: f32) -> vec2<f32> {
    let s = max(size, 1e-3);
    var p = position;
    var v = velocity;
    if (p <= 0.0 || p >= s) {
        var phase = abs(p);
        if (!is_finite_f32(phase)) {
            return vec2<f32>(1e-5, -abs(v));
        }
        // A remainder is needed only for an overshoot of at least two widths.
        if (phase - s >= s) {
            phase %= 2.0 * s;
        }
        if (phase >= s) {
            p = s - (phase - s);
            v = -abs(v);
        } else {
            p = phase;
            v = abs(v);
        }
    }
    return vec2<f32>(clamp(p, 1e-5, s - 1e-5), v);
}

fn clamp_vel(vel: vec3<f32>, v_max: f32) -> vec3<f32> {
    return clamp_vec3_finite(vel, max(v_max, 1e-3));
}

@compute @workgroup_size(64, 1, 1)
fn verlet_half(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    var p = particles[id];
    var a_data = aux[id];

    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let integrator = uniforms.modes.x; // 0=Verlet, 1=Langevin, 2=Minimize
    let step_idx = uniforms.modes.z;
    let rng_key = uniforms.modes.w;

    let dt = uniforms.step_params.x;
    let v_max = uniforms.step_params.y;
    let gamma = max(uniforms.step_params.w, 0.0);
    let target_v2 = max(uniforms.thermo_params.x, 0.0);

    var pos = p.pos_radius.xyz;
    let old_pos = pos;
    var vel = p.vel_inv_mass.xyz;
    let inv_mass = p.vel_inv_mass.w;
    var force = p.force_pot.xyz;

    if (!is_finite_vec3(vel)) {
        vel = vec3<f32>(0.0, 0.0, 0.0);
    }
    if (!is_finite_vec3(force)) {
        force = vec3<f32>(0.0, 0.0, 0.0);
    }

    if (!is_3d) {
        pos.z = 0.0;
        vel.z = 0.0;
        force.z = 0.0;
    }

    let compensated = EXTENDED_DRIFT && (uniforms.flags.z & 4u) != 0u;
    let rotate = EXTENDED_DRIFT && (uniforms.flags.z & 8u) != 0u;
    if (compensated) {
        pos = vec3<f32>(0.0);
    }
    if (integrator == 2u) {
        // Minimize: steepest descent step proportional to force
        let step_vec = force * inv_mass * dt;
        let max_disp = min(max(v_max, 1e-3) * dt, uniforms.thermo_params.z);
        let disp = clamp_vec3_finite(step_vec, max_disp);
        pos += disp;
        vel = vec3<f32>(0.0, 0.0, 0.0);
    } else if (integrator == 1u) {
        // Langevin BAOAB: B (half-kick), A (half-drift), O (OU noise), A (half-drift)
        vel += 0.5 * dt * force * inv_mass;
        vel = clamp_vel(vel, v_max);
        if (rotate) {
            pos += drift(&vel, 0.5 * dt, inv_mass, p.p_meta.x);
        } else {
            pos += 0.5 * dt * vel;
        }

        let dim = select(2.0, 3.0, is_3d);
        let kT = max(target_v2 / dim, 0.0);
        let c1 = exp(-clamp(gamma * dt, 0.0, 40.0));
        let sigma_v = sqrt(max((1.0 - c1 * c1) * kT * inv_mass, 0.0));

        let orig_id = p.p_meta.y;
        let mix0 = pcg_hash(orig_id ^ (step_idx * 747796405u) ^ rng_key);
        let mix1 = pcg_hash(mix0 ^ 0x9e3779b9u);
        let mix2 = pcg_hash(mix1 ^ 0x85ebca6bu);
        let mix3 = pcg_hash(mix2 ^ 0xc2b2ae35u);
        let g01 = rand_normal2(mix0, mix1);
        let g23 = rand_normal2(mix2, mix3);
        let noise = vec3<f32>(g01.x, g01.y, select(0.0, g23.x, is_3d));

        vel = c1 * vel + sigma_v * noise;
        vel = clamp_vel(vel, v_max);
        if (rotate) {
            pos += drift(&vel, 0.5 * dt, inv_mass, p.p_meta.x);
        } else {
            pos += 0.5 * dt * vel;
        }
    } else {
        // Velocity Verlet: half-kick + full drift
        vel += 0.5 * dt * force * inv_mass;
        if (rotate) {
            pos += drift(&vel, dt, inv_mass, p.p_meta.x);
        } else {
            pos += dt * vel;
        }
    }

    if (!is_3d) {
        pos.z = 0.0;
        vel.z = 0.0;
    }

    // With compensation the variable pos holds just the two accumulated drifts.
    let raw_disp = pos - old_pos;
    var unwrapped = a_data.unwrapped_local.xyz + raw_disp;
    let index = uniforms.counts.x + 2u * id;
    var error = vec3<f32>(0.0);
    var continuous_error = vec3<f32>(0.0);
    if (compensated) {
        let x = add_drift(old_pos, pos, aux[index].unwrapped_local.xyz);
        let u = add_drift(a_data.unwrapped_local.xyz, pos, aux[index + 1u].unwrapped_local.xyz);
        error = x.error;
        continuous_error = u.error;
        pos = x.value;
        unwrapped = u.value;
    }
    let predicted = pos;

    // Apply boundary conditions
    let bx = max(uniforms.box_size.x, 1e-3);
    let by = max(uniforms.box_size.y, 1e-3);
    let bz = max(uniforms.box_size.z, 1e-3);

    if (boundary == 0u && compensated) {
        let x = wrap_drift(pos.x, bx, error.x);
        let y = wrap_drift(pos.y, by, error.y);
        let z = wrap_drift(pos.z, bz, error.z);
        pos = vec3<f32>(x.x, y.x, select(0.0, z.x, is_3d));
        error = vec3<f32>(x.y, y.y, select(0.0, z.y, is_3d));
    } else if (boundary == 0u) {
        pos.x = grid_wrap_coord(pos.x, bx);
        pos.y = grid_wrap_coord(pos.y, by);
        if (is_3d) {
            pos.z = grid_wrap_coord(pos.z, bz);
        }
    } else if (boundary == 2u) {
        let rx = reflect_axis(pos.x, vel.x, bx);
        pos.x = rx.x;
        vel.x = rx.y;
        let ry = reflect_axis(pos.y, vel.y, by);
        pos.y = ry.x;
        vel.y = ry.y;
        if (is_3d) {
            let rz = reflect_axis(pos.z, vel.z, bz);
            pos.z = rz.x;
            vel.z = rz.y;
        }
        unwrapped = pos;
    } else {
        // SoftWall: keep particles strictly inside the grid bounds if velocity carried them slightly out
        pos.x = clamp(pos.x, SOFT_WALL_CLAMP_EPS, max(bx - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        pos.y = clamp(pos.y, SOFT_WALL_CLAMP_EPS, max(by - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        if (is_3d) {
            pos.z = clamp(pos.z, SOFT_WALL_CLAMP_EPS, max(bz - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        }
        unwrapped = pos;
    }

    if (!is_3d) {
        unwrapped.z = 0.0;
    }
    if (compensated) {
        if (boundary != 0u) {
            error = select(error, vec3<f32>(0.0), predicted != pos);
            continuous_error = error;
        }
        aux[index].unwrapped_local = vec4<f32>(error, 0.0);
        aux[index + 1u].unwrapped_local = vec4<f32>(continuous_error, 0.0);
    }

    p.pos_radius = vec4<f32>(pos, p.pos_radius.w);
    p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    a_data.unwrapped_local = vec4<f32>(unwrapped, a_data.unwrapped_local.w);
    particles[id] = p;
    aux[id] = a_data;
}

struct DriftSum {
    value: vec3<f32>,
    error: vec3<f32>,
};

// Use the actual single-precision representation. Plain (a+b)-a can be
// reassociated into b by a fast-math driver, erasing the very error we need.
// Flush subnormals consistently with devices that already do so.
fn drift_f32(value: vec3<f32>) -> vec3<f32> {
    let bits = bitcast<vec3<u32>>(value);
    let normal = (bits & vec3<u32>(0x7f800000u)) != vec3<u32>(0u);
    return bitcast<vec3<f32>>(select(vec3<u32>(0u), bits, normal));
}

fn add_drift(base: vec3<f32>, step: vec3<f32>, carry: vec3<f32>) -> DriftSum {
    let delta = step + carry;
    // FastTwoSum with the larger operand first on each axis.
    let swap = abs(delta) > abs(base);
    let large = select(base, delta, swap);
    let small = select(delta, base, swap);
    let sum = drift_f32(large + small);
    let rounded = drift_f32(sum - large);
    return DriftSum(sum, small - rounded);
}

fn wrap_drift(x: f32, edge: f32, carry: f32) -> vec2<f32> {
    if (x >= 0.0 && x < edge) { return vec2<f32>(x, carry); }
    if (x < 0.0 && x >= -edge) {
        let y = drift_f32(vec3<f32>(x + edge)).x;
        let offset = drift_f32(vec3<f32>(y - edge)).x;
        return vec2<f32>(select(0.0, y, y < edge), carry + (x - offset));
    }
    if (x >= edge && x - edge < edge) { return vec2<f32>(x - edge, carry); }
    return vec2<f32>(grid_wrap_coord(x, edge), carry);
}

// Move into the new live box. Unwrapped positions and their residuals
// accumulate only integrated displacements and must not follow box motion.
@compute @workgroup_size(64, 1, 1)
fn barostat_rescale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let factor = uniforms.thermo_params.w;
    let axes = select(vec3<bool>(true, true, false), vec3<bool>(true), uniforms.counts.z != 0u);
    let p = particles[id];
    let scaled = p.pos_radius.xyz * factor;
    // Rounding can land exactly on the upper edge, which is the same point as zero.
    let inside = select(vec3<f32>(0.0), scaled, scaled < uniforms.box_size.xyz);
    particles[id].pos_radius = vec4<f32>(select(p.pos_radius.xyz, inside, axes), p.pos_radius.w);
    particles[id].vel_inv_mass = vec4<f32>(
        select(p.vel_inv_mass.xyz, p.vel_inv_mass.xyz / factor, axes),
        p.vel_inv_mass.w,
    );
    if ((uniforms.flags.z & 4u) != 0u) {
        let index = uniforms.counts.x + 2u * id;
        aux[index].unwrapped_local *= factor;
    }
}
