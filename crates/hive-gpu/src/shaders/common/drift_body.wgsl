    // Kick, drift and boundaries of particle `id`. The two entry points include this text, because
    // a shared function might be compiled with another contraction of the same arithmetic.
    // The new state stays in `p` and `a_data`.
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

    let compensated = EXTENDED_DRIFT && (uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u;
    let rotate = EXTENDED_DRIFT && (uniforms.flags.z & SIM_FLAG_MAGNETIC_ROTATION) != 0u;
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
    let wrapped_idx = aux_wrapped_residual_index(uniforms.counts.x, id);
    let unwrapped_idx = aux_unwrapped_residual_index(uniforms.counts.x, id);
    var error = vec3<f32>(0.0);
    var continuous_error = vec3<f32>(0.0);
    if (compensated) {
        let x = add_drift(old_pos, pos, aux[wrapped_idx].unwrapped_local.xyz);
        let u = add_drift(a_data.unwrapped_local.xyz, pos, aux[unwrapped_idx].unwrapped_local.xyz);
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
        aux[wrapped_idx].unwrapped_local = vec4<f32>(error, 0.0);
        aux[unwrapped_idx].unwrapped_local = vec4<f32>(continuous_error, 0.0);
    }

    p.pos_radius = vec4<f32>(pos, p.pos_radius.w);
    p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    a_data.unwrapped_local = vec4<f32>(unwrapped, a_data.unwrapped_local.w);
    particles[id] = p;
    aux[id] = a_data;
