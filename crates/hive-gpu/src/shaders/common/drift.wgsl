// Functions of the first half of a step. The including shader declares `uniforms` and `species`.
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/drift_sums.wgsl"

// Compile out the alternative drift arithmetic on legacy trajectories.
// A dynamic branch can change multiply-add contraction even when never taken.
override EXTENDED_DRIFT: bool = false;

// The implicit midpoint rotation preserves speed in a uniform magnetic field.
// Return the displacement and leave the rotated velocity for the next kick.
fn drift(v: ptr<function, vec3<f32>>, h: f32, inv_mass: f32, kind: u32) -> vec3<f32> {
    let initial = *v;
    if (kind >= uniforms.counts.y) { return h * initial; }
    let sp = species[kind];
    let field = sp.magnetic_vec;
    let charge = species_magnetic_rotation_charge(sp);
    if (charge == 0.0) { return h * initial; }
    let t = (field.xyz * charge) * (0.5 * h * inv_mass);
    let inv_scale = 1.0 / max(1.0, max(abs(t.x), max(abs(t.y), abs(t.z))));
    let axis = t * inv_scale;
    let factor = 2.0 / (inv_scale * inv_scale + dot(axis, axis));
    *v = initial + cross(initial * inv_scale + cross(initial, axis), axis) * factor;
    return (initial + *v) * (0.5 * h);
}

fn clamp_vel(vel: vec3<f32>, v_max: f32) -> vec3<f32> {
    return clamp_vec3_finite(vel, max(v_max, 1e-3));
}
