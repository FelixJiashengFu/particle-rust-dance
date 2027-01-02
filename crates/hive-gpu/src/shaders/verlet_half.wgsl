// First half of integration step: Velocity Verlet half-kick + drift,
// Langevin BAOAB (B-A-O-A), or steepest-descent Minimize.
// Updates AuxParticleGpu.unwrapped_local.xyz for MSD across periodic boundaries.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cluster_by_orig: array<i32>;
@group(0) @binding(4) var<storage, read> species: array<SpeciesGpu>;

// #include "common/drift.wgsl"

@compute @workgroup_size(64, 1, 1)
fn apply_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let oid = particles[id].p_meta.y;
    if (oid < arrayLength(&cluster_by_orig)) {
        let cid = cluster_by_orig[oid];
        particles[id].p_meta.z = select(u32(cid), 0xFFFFFFFFu, cid < 0);
    } else {
        particles[id].p_meta.z = 0xFFFFFFFFu;
    }
}

@compute @workgroup_size(64, 1, 1)
fn verlet_half(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

// #include "common/drift_body.wgsl"
}

// Move into the new live box. Unwrapped positions and their residuals
// accumulate only integrated displacements and must not follow box motion.
@compute @workgroup_size(64, 1, 1)
fn barostat_rescale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let factor = uniforms.thermo_params.w;
    let axes = select(vec3<bool>(true, true, false), vec3<bool>(true), uniforms.counts.z != 0u);
    let p = particles[id];
    let scaled = p.pos_radius.xyz * factor;
    // Rounding can land exactly on the upper edge, which is the same point as zero.
    let inside = select(vec3<f32>(0.0), scaled, scaled < uniforms.box_size.xyz);
    particles[id].pos_radius = vec4<f32>(select(p.pos_radius.xyz, inside, axes), p.pos_radius.w);
    particles[id].vel_inv_mass = vec4<f32>(
        select(p.vel_inv_mass.xyz, p.vel_inv_mass.xyz / factor, axes),
        p.vel_inv_mass.w,
    );
    if ((uniforms.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0u) {
        let index = aux_wrapped_residual_index(uniforms.counts.x, id);
        aux[index].unwrapped_local *= factor;
    }
}
