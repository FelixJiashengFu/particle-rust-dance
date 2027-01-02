    // Forces that do not come from other particles, added to `total_force` and `total_pe`. Included as
    // text for the reason given in drift_body.wgsl.
    // 5 individual / external forces from SpeciesGpu
    if (type_i < num_species) {
        let sp = species[type_i];
        let indiv_flags = u32(sp.convert_meta.y);
        if (indiv_flags != 0u) {
            let mass = sp.phys.y;
            let charge = sp.phys.w;
            let q_eff = select(1.0, charge, abs(charge) > 1e-6);

            if ((indiv_flags & INDIV_GRAVITY) != 0u) {
                let fg = sp.gravity_vec.xyz * mass;
                total_force += fg;
                total_pe -= dot(fg, pos_i);
            }
            if ((indiv_flags & INDIV_ELECTRIC) != 0u) {
                let fe = sp.electric_vec.xyz * q_eff;
                total_force += fe;
                total_pe -= dot(fe, pos_i);
            }
            if ((indiv_flags & INDIV_MAGNETIC) != 0u) {
                total_force += cross(vel_i, sp.magnetic_vec.xyz) * q_eff;
            }
            if ((indiv_flags & INDIV_VORTEX) != 0u) {
                let d_v = pos_i - sp.vortex_params.xyz;
                let r_xy = vec3<f32>(d_v.x, d_v.y, 0.0);
                let dist = sqrt(max(dot(r_xy, r_xy), 1.0));
                let tang = vec3<f32>(-d_v.y, d_v.x, 0.0) / dist;
                total_force += tang * sp.vortex_params.w - r_xy * (species_vortex_inward_pull(sp) / dist);
            }
            if ((indiv_flags & INDIV_HARMONIC_TRAP) != 0u) {
                var d_t = pos_i - sp.trap_params.xyz;
                if (!is_3d) {
                    d_t.z = 0.0;
                }
                let k = sp.trap_params.w;
                total_force -= d_t * k;
                total_pe += 0.5 * k * dot(d_t, d_t);
            }
        }
    }

    // SoftWall WCA boundaries
    if (boundary == 1u) {
        let w_sig = uniforms.wall_cutoff.x;
        let w_eps = uniforms.wall_cutoff.y;
        let bx = max(uniforms.box_size.x, 1e-3);
        let by = max(uniforms.box_size.y, 1e-3);
        let bz = max(uniforms.box_size.z, 1e-3);

        let w0 = eval_wca(max(pos_i.x, -0.09) + 0.1, w_sig, w_eps);
        total_force.x += clamp(w0.y, -max_f, max_f);
        total_pe += w0.x;

        let w1 = eval_wca(max(bx - pos_i.x, -0.09) + 0.1, w_sig, w_eps);
        total_force.x -= clamp(w1.y, -max_f, max_f);
        total_pe += w1.x;

        let w2 = eval_wca(max(pos_i.y, -0.09) + 0.1, w_sig, w_eps);
        total_force.y += clamp(w2.y, -max_f, max_f);
        total_pe += w2.x;

        let w3 = eval_wca(max(by - pos_i.y, -0.09) + 0.1, w_sig, w_eps);
        total_force.y -= clamp(w3.y, -max_f, max_f);
        total_pe += w3.x;

        if (is_3d) {
            let w4 = eval_wca(max(pos_i.z, -0.09) + 0.1, w_sig, w_eps);
            total_force.z += clamp(w4.y, -max_f, max_f);
            total_pe += w4.x;

            let w5 = eval_wca(max(bz - pos_i.z, -0.09) + 0.1, w_sig, w_eps);
            total_force.z -= clamp(w5.y, -max_f, max_f);
            total_pe += w5.x;
        }
    }

    if (!is_3d) {
        total_force.z = 0.0;
    }
