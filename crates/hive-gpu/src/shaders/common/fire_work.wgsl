// What a particle adds to the sums of a FIRE step.
// #include "common/numeric.wgsl"

fn finite_or_zero(v: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), v, is_finite_vec3(v));
}

// [power, force squared, speed squared, force squared]. The last lane is for the maximum.
fn work_of(p_force: vec3<f32>, p_velocity: vec3<f32>) -> vec4<f32> {
    let f = finite_or_zero(p_force);
    let v = finite_or_zero(p_velocity);
    return sanitize_vec4(vec4<f32>(dot(f, v), dot(f, f), dot(v, v), dot(f, f)));
}
