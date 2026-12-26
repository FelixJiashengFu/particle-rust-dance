//! Compensated coordinate accumulation. The residual is attached to the same
//! particle through sorting, pressure moves, and exact checkpoints.
use super::{apply_boundary, AuxParticleGpu, BoundaryMode, StepParams, Vec3};

#[inline]
fn add(base: Vec3, displacement: Vec3, carry: &mut AuxParticleGpu) -> Vec3 {
    let delta = displacement + Vec3::from_slice(&carry.unwrapped_local);
    let sum = base + delta;
    // TwoSum, including the case |delta| > |base| after a periodic crossing.
    let rounded = sum - base;
    let error = (base - (sum - rounded)) + (delta - rounded);
    carry.unwrapped_local = error.extend(0.0).to_array();
    sum
}

#[inline]
fn wrap(x: f32, edge: f32, error: &mut f32) -> f32 {
    if x >= 0.0 && x < edge {
        return x;
    }
    let y = if x < 0.0 && x >= -edge {
        let y = x + edge;
        // A tiny negative coordinate can be rounded all the way to the edge.
        *error += x - (y - edge);
        y
    } else {
        x.rem_euclid(edge)
    };
    if y < edge {
        y
    } else {
        0.0
    }
}

#[inline]
pub(super) fn advance(
    p: StepParams,
    old: Vec3,
    pos: &mut Vec3,
    vel: &mut Vec3,
    unwrapped: &mut Vec3,
    errors: &mut [AuxParticleGpu],
) {
    let step = *pos;
    *pos = add(old, step, &mut errors[0]);
    let axes = if p.is_3d { 3 } else { 2 };
    if p.boundary == BoundaryMode::Periodic {
        *unwrapped = add(*unwrapped, step, &mut errors[1]);
        for axis in 0..axes {
            pos[axis] = wrap(
                pos[axis],
                p.box_arr[axis],
                &mut errors[0].unwrapped_local[axis],
            );
        }
    } else {
        let predicted = *pos;
        apply_boundary(pos, vel, unwrapped, p.boundary, p.box_arr, p.is_3d);
        for axis in 0..axes {
            if pos[axis] != predicted[axis] {
                errors[0].unwrapped_local[axis] = 0.0;
            }
        }
        errors[1] = errors[0];
    }
    if !p.is_3d {
        pos.z = 0.0;
        unwrapped.z = 0.0;
    }
}
