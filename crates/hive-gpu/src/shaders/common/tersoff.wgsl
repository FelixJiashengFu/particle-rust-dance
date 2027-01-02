// Shared Tersoff smooth cutoff value and derivative helpers.

// Returns `vec2(fc, dfc/dr)` for the Tersoff smooth cutoff centered at `cutoff_r` with half-width `cutoff_d`.
fn tersoff_cutoff(r: f32, cutoff_r: f32, cutoff_d: f32) -> vec2<f32> {
    let d = max(cutoff_d, 1e-5);
    let lower = cutoff_r - d;
    let upper = cutoff_r + d;
    if (r <= lower) {
        return vec2<f32>(1.0, 0.0);
    } else if (r >= upper) {
        return vec2<f32>(0.0, 0.0);
    } else {
        let arg = 1.57079632679 * (r - cutoff_r) / d;
        let fc = 0.5 - 0.5 * sin(arg);
        let dfc = -(0.78539816339 / d) * cos(arg);
        return vec2<f32>(fc, dfc);
    }
}

// Returns only the Tersoff smooth cutoff weight `fc(r)`.
fn tersoff_fc(r: f32, cutoff_r: f32, cutoff_d: f32) -> f32 {
    return tersoff_cutoff(r, cutoff_r, cutoff_d).x;
}

// Avoid a systematic error in a small net virial formed by cancelling large
// attractive and repulsive terms. Reduce in natural units before exponentiating.
// ln(2) is split so that k * hi is exact for all k in this range.
fn coordination_decay(rate: f32, r: f32) -> f32 {
    let x = rate * r;
    if (x > 80.0) { return exp(-x); }
    let k = round(x * 1.4426950408889634);
    let reduced = fma(-rate, r, k * 0.693145751953125) + k * 1.4286068203094172e-6;
    let scale = bitcast<f32>((127u - u32(k)) << 23u);
    return scale * exp(reduced);
}

// Refine a hardware square root with its residual. Called only at r >= 1e-5.
fn pair_distance(d2: f32) -> f32 {
    let r = sqrt(d2);
    if ((PAIR_PRECISION & PAIR_PRECISION_COORDINATION) == 0u) { return r; }
    return r + fma(-r, r, d2) * (0.5 / r);
}

// (b, db/dz). Only raise a base <= 1 to a large power. The conservative
// model requires n >= 1, so the one-sided derivative at z = 0 is finite.
fn coordination_order(z: f32, beta: f32, n: f32) -> vec2<f32> {
    let x = beta * z;
    if (x == 0.0) {
        return vec2<f32>(1.0, select(0.0, -0.5 * beta, n == 1.0));
    }
    var scale = 1.0;
    var power = 0.0;
    var fraction = 0.0;
    if (x <= 1.0) {
        power = pow(x, n);
        fraction = power / (1.0 + power);
    } else {
        scale = 1.0 / sqrt(x);
        power = pow(1.0 / x, n);
        fraction = 1.0 / (1.0 + power);
    }
    let b = scale * pow(1.0 + power, -0.5 / n);
    return vec2<f32>(b, -0.5 * b * (fraction / z));
}
