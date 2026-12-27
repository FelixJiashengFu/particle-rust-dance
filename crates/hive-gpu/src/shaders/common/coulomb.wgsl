// Pair term of the `electrostatics` block. Kept in parity with `hive_core::potentials::coulomb`.
// #include "common_physics.wgsl"

// erfc(ar)/r and its negative derivative. The rational formula 7.1.26 of Abramowitz and Stegun,
// Handbook of Mathematical Functions, has an error below 1.5e-7.
fn damped_coulomb(r: f32, alpha: f32) -> vec2<f32> {
    let inv_r = 1.0 / r;
    if (alpha <= 0.0) {
        return vec2<f32>(inv_r, inv_r * inv_r);
    }
    let x = alpha * r;
    let gauss = exp(-x * x);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let p = -1.4531521 + t * 1.0614054;
    let scaled = t * (0.2548296 + t * (-0.28449672 + t * (1.4214138 + t * p)));
    let potential = scaled * gauss * inv_r;
    return vec2<f32>(potential, (potential + 1.1283792 * alpha * gauss) * inv_r);
}

// `lanes` is [k_e q_i q_j, alpha, cutoff, w]. A positive w is the edge force of a damped shifted
// force. Otherwise the pair belongs to an Ewald sum (alpha > 0) or to a reaction field.
fn eval_coulomb(r: f32, lanes: vec4<f32>) -> vec2<f32> {
    if (r >= lanes.z) {
        return vec2<f32>(0.0, 0.0);
    }
    let r_safe = max(r, R_SAFE_MIN);
    var vf = damped_coulomb(r_safe, lanes.y);
    if (lanes.w > 0.0) {
        let edge = damped_coulomb(lanes.z, lanes.y).x;
        vf = vec2<f32>(vf.x - edge + lanes.w * (r_safe - lanes.z), vf.y - lanes.w);
    } else if (lanes.y <= 0.0) {
        let edge = 1.0 / lanes.z - 0.5 * lanes.w * lanes.z * lanes.z;
        vf = vec2<f32>(vf.x - 0.5 * lanes.w * r_safe * r_safe - edge, vf.y + lanes.w * r_safe);
    }
    return lanes.x * vf;
}
