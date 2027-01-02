// Sutton-Chen form of the Finnis-Sinclair potential for metals. Kept in parity with
// `hive_core::potentials::metal`, which has the equations and the papers.
// The including shader declares `pair_table`.
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"

// The multiplier S and -dS/dr in the switching interval. Work from
// the closer endpoint to avoid cancellation at switchOff.
fn switch_profile(r: f32, on: f32, off: f32) -> vec2<f32> {
    let width = off - on;
    let t = clamp(min(r-on, off-r) / width, 0.0, 0.5);
    let y = t*t*t*(10.0 + t*(6.0*t-15.0));
    let slope = 30.0*t*t*(1.0-t)*(1.0-t) / width;
    return vec2<f32>(select(y, 1.0-y, r-on <= off-r), slope);
}

// x^p. The published exponents are whole numbers, and the mean of two of them is a multiple of one
// half. Multiplication then rounds less than exp and log on a GPU.
fn metal_power(x: f32, p: f32) -> f32 {
    let halves = u32(2.0 * p);
    if (f32(halves) != 2.0 * p) {
        return pow(x, p);
    }
    var result = 1.0;
    if ((halves & 1u) != 0u) { result = sqrt(x); }
    var square = x;
    for (var rest = halves >> 1u; rest != 0u; rest >>= 1u) {
        if ((rest & 1u) != 0u) { result *= square; }
        square *= square;
    }
    return result;
}

fn metal_ratio(a: f32, r: f32) -> f32 {
    return min(a / max(r, R_SAFE_MIN), SIGMA_RATIO_MAX);
}

// What one neighbor at distance r adds to the density of an atom.
fn metal_density(pair_idx: u32, r: f32) -> f32 {
    let interval = pair_table[pair_idx].sw_angle.zw;
    if (r >= interval.y) { return 0.0; }
    let args = pair_sutton_chen_params(pair_table[pair_idx]);
    let density = metal_power(metal_ratio(args.y, r), args.w);
    if (r <= interval.x) { return density; }
    return density * switch_profile(r, interval.x, interval.y).x;
}

// Energy of the repulsion and force of the pair. `slopes` is the sum of dF/drho at both atoms. The
// repulsion and the pull of the densities nearly cancel, so the caller caps their sum only.
fn eval_metal(pair_idx: u32, r: f32, slopes: f32, profile: vec2<f32>) -> vec2<f32> {
    let args = pair_sutton_chen_params(pair_table[pair_idx]);
    let x = metal_ratio(args.y, r);
    let v = args.x * metal_power(x, args.z);
    let pull = slopes * metal_power(x, args.w);
    let force = (args.z * v + args.w * pull) / max(r, R_SAFE_MIN);
    return vec2<f32>(v * profile.x, force * profile.x + (v + pull) * profile.y);
}

// F(rho) from its slope at the atom, F = strength^2 / (2 F'). Zero without neighbors.
fn embedding_energy(like_pair: u32, slope: f32) -> f32 {
    if (slope >= 0.0 || (pair_table[like_pair].p_meta.x & PAIR_SUTTON_CHEN) == 0u) { return 0.0; }
    let strength = pair_sutton_chen_strength(pair_table[like_pair]);
    return 0.5 * strength * (strength / slope);
}
