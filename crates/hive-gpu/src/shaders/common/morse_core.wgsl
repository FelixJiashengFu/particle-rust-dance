// Compensated pure Morse pairs below both re and switchOn. Two nearby
// particles can each contribute ~1000 to an axis whose final force is ~0.01.
// Carry the roundoff of the steep exponential until the Cartesian projection.
// The full switch and mixed-potential paths continue to use eval_pairwise.
fn use_morse_core(pair_idx: u32, flags: u32, r: f32) -> bool {
    if (!RADIAL_SWITCHES || (PAIR_PRECISION & 1u) == 0u || flags != PAIR_MORSE) {
        return false;
    }
    return pair_table[pair_idx].p_meta.w == PAIR_MORSE &&
        r <= min(pair_table[pair_idx].morse.z, pair_table[pair_idx].sw_angle.z);
}

// Expose the rounded value before recovering a residual. Prevents fast-math
// reassociation of (a+b)-a, as in the compensated coordinate update.
fn core_round(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    return bitcast<f32>(select(0u, bits, (bits & 0x7f800000u) != 0u));
}

fn core_sum(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let swap = abs(b.x) > abs(a.x);
    let large = select(a.x,b.x,swap);
    let small = select(b.x,a.x,swap);
    let high = core_round(large + small);
    let tail = core_round(small - core_round(high-large));
    let low = core_round(tail + core_round(a.y+b.y));
    let value = core_round(high + low);
    return vec2<f32>(value, core_round(low - core_round(value - high)));
}

fn core_product(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let high = core_round(a.x * b.x);
    return vec2<f32>(high, fma(a.x,b.x,-high) + (a.x*b.y + a.y*b.x));
}

fn core_square(x: f32) -> vec2<f32> {
    let high = core_round(x*x);
    return vec2<f32>(high, fma(x,x,-high));
}

// x = k*ln(2) + u, |u| <= ln(2)/2. Use the degree-ten Taylor tail
// of exp(u), retaining the two leading terms separately.
fn core_exp(x: vec2<f32>) -> vec2<f32> {
    if (x.x >= EXP_REPULSIVE_MAX || x.x <= EXP_CLAMP_MIN) {
        return vec2<f32>(exp(clamp(x.x, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX)), 0.0);
    }
    let k = round(x.x * 1.4426950408889634);
    let u = core_sum(x, vec2<f32>(-k*0.693145751953125, -k*1.4286068203094172e-6));
    var p = fma(u.x, 1.0/3628800.0, 1.0/362880.0);
    p = fma(u.x,p,1.0/40320.0);
    p = fma(u.x,p,1.0/5040.0);
    p = fma(u.x,p,1.0/720.0);
    p = fma(u.x,p,1.0/120.0);
    p = fma(u.x,p,1.0/24.0);
    p = fma(u.x,p,1.0/6.0);
    p = fma(u.x,p,0.5);
    let tail = u.x*u.x*p;
    let rest = fma(u.y, 1.0+u.x+tail, tail);
    let scale = bitcast<f32>(u32(127 + i32(k)) << 23u);
    return scale * core_sum(vec2<f32>(1.0,0.0), vec2<f32>(u.x,rest));
}

// xyz = vector force, w = energy. The stress pass uses this same projection.
fn morse_core(pair_idx: u32, dr: vec3<f32>, r: f32, cap: f32) -> vec4<f32> {
    let args = pair_table[pair_idx].morse.xyz;
    let d2 = core_sum(core_sum(core_square(dr.x),core_square(dr.y)),core_square(dr.z));
    let residual = (fma(-r,r,d2.x) + d2.y) * (0.5/r);
    let delta = core_sum(vec2<f32>(args.z,0.0),vec2<f32>(-r,-residual));
    let q = core_exp(core_product(vec2<f32>(args.y,0.0),delta));
    let dq = core_product(vec2<f32>(args.x,0.0),q);
    let potential = core_product(dq, core_sum(q,vec2<f32>(-2.0,0.0)));
    let magnitude = core_product(core_product(dq,vec2<f32>(2.0*args.y,0.0)),
                                 core_sum(q,vec2<f32>(-1.0,0.0)));
    let force = select(magnitude, vec2<f32>(clamp(magnitude.x,-cap,cap),0.0), abs(magnitude.x) >= cap);
    let factor = core_round(force.x / r);
    let correction = (fma(-factor,r,force.x) + force.y - factor*residual) / r;
    return vec4<f32>(fma(dr,vec3<f32>(factor),dr*correction),potential.x+potential.y);
}
