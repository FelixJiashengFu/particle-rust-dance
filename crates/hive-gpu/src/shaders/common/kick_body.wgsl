    // Brush, force cap and second half-kick: changes `force` and `vel` of particle `p`. Included as
    // text for the reason given in drift_body.wgsl.
    // Interactive mouse brush
    let brush_mode = uniforms.flags.x;
    let brush_r = uniforms.brush_pos.w;
    let brush_str = uniforms.brush_dir.w;
    if (brush_mode != 0u && brush_r > 1e-4) {
        var d_b = min_image_delta(
            p.pos_radius.xyz,
            uniforms.brush_pos.xyz,
            uniforms.box_size.xyz,
            uniforms.counts.w,
            is_3d,
        );
        if (!is_3d) {
            d_b.z = 0.0;
        }
        let d2 = dot(d_b, d_b);
        if (d2 < brush_r * brush_r) {
            let dist = sqrt(max(d2, 1e-6));
            let falloff = 1.0 - dist / brush_r;
            if (brush_mode == 1u) {
                // Attract
                force -= (d_b / dist) * (brush_str * falloff * mass);
            } else if (brush_mode == 2u) {
                // Repel
                force += (d_b / dist) * (brush_str * falloff * mass);
            } else if (brush_mode == 3u) {
                // Vortex
                var axis = uniforms.brush_dir.xyz;
                if (!is_3d || dot(axis, axis) < 1e-6) {
                    axis = vec3<f32>(0.0, 0.0, 1.0);
                } else {
                    axis = normalize(axis);
                }
                let tang = cross(axis, d_b / dist);
                force += tang * (brush_str * falloff * mass);
            } else if (brush_mode == 4u) {
                // Heat: thermal kick
                let mix0 = pcg_hash(p.p_meta.y ^ (uniforms.modes.z * 747796405u) ^ uniforms.modes.w ^ 0x41c64e6du);
                let mix1 = pcg_hash(mix0 ^ 0x9e3779b9u);
                let mix2 = pcg_hash(mix1 ^ 0x85ebca6bu);
                let mix3 = pcg_hash(mix2 ^ 0xc2b2ae35u);
                let g01 = rand_normal2(mix0, mix1);
                let g23 = rand_normal2(mix2, mix3);
                let kick = vec3<f32>(g01.x, g01.y, select(0.0, g23.x, is_3d));
                vel += kick * (brush_str * falloff * sqrt(max(dt, 1e-5)) * 0.4);
            } else if (brush_mode == 5u) {
                // Freeze
                let damp = max(1.0 - clamp(brush_str * falloff * dt * 2.0, 0.0, 0.95), 0.0);
                vel *= damp;
            }
        }
    }

    if (!is_3d) {
        force.z = 0.0;
    }
    force = clamp_vec3_finite(force, f_max);

    if (integrator == 2u) {
        vel = vec3<f32>(0.0, 0.0, 0.0);
    } else {
        if (!is_finite_vec3(vel)) {
            vel = vec3<f32>(0.0, 0.0, 0.0);
        }
        vel += 0.5 * dt * force * inv_mass;
    }

    if (!is_3d) {
        vel.z = 0.0;
    }
    vel = clamp_vec3_finite(vel, v_max);
