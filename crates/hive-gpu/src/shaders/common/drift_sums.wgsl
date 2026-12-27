// Reflecting walls and compensated coordinate sums, shared by all passes that move particles.
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"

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
