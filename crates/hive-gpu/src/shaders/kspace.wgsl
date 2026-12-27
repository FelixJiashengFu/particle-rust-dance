// Reciprocal part of the Ewald sum by direct summation over wave vectors k = 2 pi n / L.
//
// `kspace_sites` turns positions into fractions of the box, `kspace_structure` adds up
// rho(k) = sum q exp(i k.r) over the particles, and `kspace_forces` sums over the wave vectors for
// every particle. It leaves force, energy and virial where `sw_eval_three_body` leaves its own,
// and the force pass continues from there. With a neighbor list the particles stay where they are,
// and `kspace_seeds` leaves the same numbers in buffers of their own.
//
// The sums over particles must not depend on the storage order then, which tells when the list was
// built. `kspace_exact_structure` makes them of integers, as in common/exact_sums.wgsl. Runs that
// sort the particles in every step gain nothing from that, and it would make them a sixth slower.
//
// The wave vectors come in groups of eight that differ in the component along one axis only. One
// sine and cosine per group and rotations by fixed angles then give all eight phases.
//
// A phase is an integer times a fraction. In units of 2 pi / 2^32 its product is exact modulo a
// full turn, because u32 arithmetic wraps, however large n is. The sine and cosine come from
// polynomials, because WGSL allows errors of 2^-11 in its own.

// #include "common/sim_types.wgsl"
// #include "common/exact_sums.wgsl"

struct ChargeSite {
    fraction: vec3<u32>, // position / box edge in units of 2^-32
    charge: f32,
    // Rotations by one to four steps along the inner axis.
    step_cos: vec4<f32>,
    step_sin: vec4<f32>,
};

// Member i has the vector n + (i + 1) along the inner axis. The weights contain the box volume.
// Members that only fill up a group have none. The vector zero carries the background. n.w holds
// the energy (first group) and the virial (second group) of a unit charge with its own cloud.
struct WaveGroup {
    n: vec4<i32>,
    energy: array<vec4<f32>, 2>,
    virial: array<vec4<f32>, 2>,
};

// rho(k) times the energy weight. The particles read these numbers over and over, so everything
// that does not depend on the particle is already in them.
struct Structure {
    re: array<vec4<f32>, 2>,
    im: array<vec4<f32>, 2>,
    virial: vec4<f32>, // [sum of the virial over the group, sum of q^2, 0, 0]
};

struct KspaceTensor {
    diagonal: vec4<f32>, // [xx, yy, zz, not used here]
    shear: vec4<f32>,    // [xy, xz, yz, 0]
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(3) var<storage, read_write> sites: array<ChargeSite>;
@group(0) @binding(4) var<storage, read> waves: array<WaveGroup>;
@group(0) @binding(5) var<storage, read_write> structure: array<Structure>;
@group(0) @binding(6) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(7) var<storage, read_write> series: array<KspaceTensor>;
// The first part of `seeds` in common/list_types.wgsl
@group(0) @binding(8) var<storage, read_write> seeds: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> virial_out: array<f32>;

const TAU: f32 = 6.2831853;
const MEMBERS: vec4<f32> = vec4<f32>(1.0, 2.0, 3.0, 4.0);

// (cos, sin) of an angle in units of 2 pi / 2^32. The polynomials are least-squares fits on an
// eighth of a turn. Over 4 million random angles the error stays below 1.3e-7.
fn unit_phase(turn: u32) -> vec2<f32> {
    let quadrant = (turn + 0x20000000u) >> 30u;
    let x = f32(bitcast<i32>(turn - (quadrant << 30u))) * 2.3283064365386963e-10;
    let t = x * x;
    let s = x * (6.28318501 + t * (-41.341629 + t * (81.5881195 - t * 75.2398376)));
    let c = 1.0 + t * (-19.7391529 + t * (64.9212418 - t * 83.5922165));
    let odd = (quadrant & 1u) != 0u;
    let cos_abs = select(c, s, odd);
    let sin_abs = select(s, c, odd);
    return vec2<f32>(
        select(cos_abs, -cos_abs, quadrant == 1u || quadrant == 2u),
        select(sin_abs, -sin_abs, (quadrant & 2u) != 0u),
    );
}

// The phases of one group: (cos, sin) of members 0 to 3 and of members 4 to 7.
struct Phases {
    cos_low: vec4<f32>,
    sin_low: vec4<f32>,
    cos_high: vec4<f32>,
    sin_high: vec4<f32>,
};

fn group_phases(n: vec3<i32>, site: ChargeSite) -> Phases {
    let m = bitcast<vec3<u32>>(n) * site.fraction;
    let base = unit_phase(m.x + m.y + m.z);
    let c = base.x * site.step_cos - base.y * site.step_sin;
    let s = base.x * site.step_sin + base.y * site.step_cos;
    let turn = vec2<f32>(site.step_cos.w, site.step_sin.w);
    return Phases(c, s, c * turn.x - s * turn.y, c * turn.y + s * turn.x);
}

fn is_3d() -> bool {
    return uniforms.counts.z != 0u;
}

// 2 pi / L, zero along the missing axis of a plane.
fn wave_unit() -> vec3<f32> {
    let unit = TAU / max(uniforms.box_size.xyz, vec3<f32>(1e-3));
    return select(vec3<f32>(unit.xy, 0.0), unit, is_3d());
}

@compute @workgroup_size(64, 1, 1)
fn kspace_sites(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let p = particles_in[id];
    let turns = p.pos_radius.xyz / max(uniforms.box_size.xyz, vec3<f32>(1e-3));
    let wrapped = min(turns - floor(turns), vec3<f32>(0.99999994));
    let fraction = vec3<u32>(wrapped * 4294967296.0);
    var charge = 0.0;
    if (p.p_meta.x < uniforms.counts.y) {
        charge = species[p.p_meta.x].phys.w;
    }
    let inner = select(fraction.y, fraction.z, is_3d());
    let one = unit_phase(inner);
    let two = unit_phase(2u * inner);
    let three = unit_phase(3u * inner);
    let four = unit_phase(4u * inner);
    sites[id] = ChargeSite(
        fraction,
        charge,
        vec4<f32>(one.x, two.x, three.x, four.x),
        vec4<f32>(one.y, two.y, three.y, four.y),
    );
}

// Keeps what the particles need of rho(k), which comes as its real and its imaginary part.
fn store_structure(g: u32, re: array<vec4<f32>, 2>, im: array<vec4<f32>, 2>, squares: f32) {
    var real = re;
    var imaginary = im;
    var virial = 0.0;
    for (var half = 0u; half < 2u; half += 1u) {
        let energy = waves[g].energy[half];
        structure[g].re[half] = energy * real[half];
        structure[g].im[half] = energy * imaginary[half];
        virial += dot(
            waves[g].virial[half],
            real[half] * real[half] + imaginary[half] * imaginary[half],
        );
    }
    structure[g].virial = vec4<f32>(virial, squares, 0.0, 0.0);
}

var<workgroup> shared_sums: array<Structure, 64>;

// One workgroup per group of wave vectors. Every thread takes each 64th particle, and the threads
// then add up in pairs. A thread per wave vector alone would leave most of a GPU idle.
@compute @workgroup_size(64, 1, 1)
fn kspace_structure(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let g = group.x;
    let n = waves[g].n.xyz;
    var re_low = vec4<f32>(0.0);
    var re_high = vec4<f32>(0.0);
    var im_low = vec4<f32>(0.0);
    var im_high = vec4<f32>(0.0);
    var squares = 0.0;
    for (var j = lid; j < uniforms.counts.x; j += 64u) {
        let site = sites[j];
        let e = group_phases(n, site);
        re_low += site.charge * e.cos_low;
        re_high += site.charge * e.cos_high;
        im_low += site.charge * e.sin_low;
        im_high += site.charge * e.sin_high;
        squares += site.charge * site.charge;
    }
    shared_sums[lid] = Structure(
        array<vec4<f32>, 2>(re_low, re_high),
        array<vec4<f32>, 2>(im_low, im_high),
        vec4<f32>(0.0, squares, 0.0, 0.0),
    );
    workgroupBarrier();
    for (var half = 32u; half > 0u; half = half >> 1u) {
        if (lid < half) {
            shared_sums[lid].re[0] += shared_sums[lid + half].re[0];
            shared_sums[lid].re[1] += shared_sums[lid + half].re[1];
            shared_sums[lid].im[0] += shared_sums[lid + half].im[0];
            shared_sums[lid].im[1] += shared_sums[lid + half].im[1];
            shared_sums[lid].virial += shared_sums[lid + half].virial;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let sum = shared_sums[0];
        store_structure(g, sum.re, sum.im, sum.virial.y);
    }
}

const THREADS: u32 = 64u;
// Terms that a thread adds up before it carries. Each has at most 2^22 units.
const PHASE_TERMS: u32 = 256u;

// cos of members 0 to 3 and of members 4 to 7, then sin of both, times the charges
struct ExactWaves {
    high: array<vec4<i32>, 4>,
    low: array<vec4<i32>, 4>,
};

var<workgroup> shared_waves: array<ExactWaves, THREADS>;
var<workgroup> shared_squares: array<vec2<i32>, THREADS>;

// What the lower digit holds beyond half a unit, in units of the upper one
fn excess(low: vec4<i32>) -> vec4<i32> {
    return (low + vec4<i32>(2097152)) >> vec4<u32>(DIGIT_BITS);
}

// Moves the excess of the lower digits to the upper ones. The value of a sum alone decides the
// digits then. The parts are written out here and in `joined`, because the shader compiler of
// Direct3D refuses a running index into a local array inside a loop of unknown length.
fn settled(sums: ExactWaves) -> ExactWaves {
    let c0 = excess(sums.low[0]);
    let c1 = excess(sums.low[1]);
    let c2 = excess(sums.low[2]);
    let c3 = excess(sums.low[3]);
    let bits = vec4<u32>(DIGIT_BITS);
    return ExactWaves(
        array<vec4<i32>, 4>(
            sums.high[0] + c0, sums.high[1] + c1, sums.high[2] + c2, sums.high[3] + c3),
        array<vec4<i32>, 4>(
            sums.low[0] - (c0 << bits),
            sums.low[1] - (c1 << bits),
            sums.low[2] - (c2 << bits),
            sums.low[3] - (c3 << bits),
        ),
    );
}

fn joined(a: ExactWaves, b: ExactWaves) -> ExactWaves {
    return ExactWaves(
        array<vec4<i32>, 4>(
            a.high[0] + b.high[0],
            a.high[1] + b.high[1],
            a.high[2] + b.high[2],
            a.high[3] + b.high[3],
        ),
        array<vec4<i32>, 4>(
            a.low[0] + b.low[0], a.low[1] + b.low[1], a.low[2] + b.low[2], a.low[3] + b.low[3]),
    );
}

// A power of two above the charges of all species, or zero without any.
fn charge_scale() -> f32 {
    var largest = 0.0;
    for (var s = 0u; s < uniforms.counts.y; s += 1u) {
        largest = max(largest, abs(species[s].phys.w));
    }
    return 2.0 * bitcast<f32>(bitcast<u32>(largest) & 0x7f800000u);
}

// The part of a group of wave vectors that thread `lid` adds up: every 64th particle.
fn partial_waves(n: vec3<i32>, lid: u32, units: f32) -> ExactWaves {
    var sums = ExactWaves();
    var j = lid;
    while (j < uniforms.counts.x) {
        let stop = min(j + THREADS * PHASE_TERMS, uniforms.counts.x);
        var cos_low = vec4<u32>(0u);
        var cos_high = vec4<u32>(0u);
        var sin_low = vec4<u32>(0u);
        var sin_high = vec4<u32>(0u);
        var terms = 0u;
        for (; j < stop; j += THREADS) {
            let site = sites[j];
            let e = group_phases(n, site);
            let q = site.charge * units;
            cos_low += bitcast<vec4<u32>>(q * e.cos_low + TO_BITS);
            cos_high += bitcast<vec4<u32>>(q * e.cos_high + TO_BITS);
            sin_low += bitcast<vec4<u32>>(q * e.sin_low + TO_BITS);
            sin_high += bitcast<vec4<u32>>(q * e.sin_high + TO_BITS);
            terms += 1u;
        }
        let bias = vec4<u32>(terms * ZERO_BITS);
        sums.low[0] += bitcast<vec4<i32>>(cos_low - bias);
        sums.low[1] += bitcast<vec4<i32>>(cos_high - bias);
        sums.low[2] += bitcast<vec4<i32>>(sin_low - bias);
        sums.low[3] += bitcast<vec4<i32>>(sin_high - bias);
        sums = settled(sums);
    }
    return sums;
}

// Digits of the sum of (charge units)^2 over the particles of a thread
fn partial_squares(lid: u32, inverse_scale: f32) -> vec2<i32> {
    var sum = vec2<i32>(0);
    for (var j = lid; j < uniforms.counts.x; j += THREADS) {
        let q = sites[j].charge * inverse_scale;
        sum.y += i32(round(q * q * DIGIT));
        let carry = sum.y >> DIGIT_BITS;
        sum += vec2<i32>(carry, -(carry << DIGIT_BITS));
    }
    return sum;
}

fn wave_value(high: vec4<i32>, low: vec4<i32>, unit: f32) -> vec4<f32> {
    return (vec4<f32>(high) * DIGIT + vec4<f32>(low)) * unit;
}

// The same as `kspace_structure`, but the result does not depend on the order of the particles.
@compute @workgroup_size(64, 1, 1)
fn kspace_exact_structure(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let g = group.x;
    let scale = charge_scale();
    var inverse_scale = 0.0;
    if (scale > 0.0) { inverse_scale = 1.0 / scale; }
    shared_waves[lid] = partial_waves(waves[g].n.xyz, lid, DIGIT * inverse_scale);
    // The same for all wave vectors
    shared_squares[lid] = vec2<i32>(0);
    if (g == 0u) { shared_squares[lid] = partial_squares(lid, inverse_scale); }
    workgroupBarrier();
    for (var half = THREADS / 2u; half > 0u; half = half >> 1u) {
        if (lid < half) {
            shared_waves[lid] = joined(shared_waves[lid], shared_waves[lid + half]);
            shared_squares[lid] += shared_squares[lid + half];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let sums = settled(shared_waves[0]);
        let unit = scale / DIGIT;
        let re = array<vec4<f32>, 2>(
            wave_value(sums.high[0], sums.low[0], unit),
            wave_value(sums.high[1], sums.low[1], unit),
        );
        let im = array<vec4<f32>, 2>(
            wave_value(sums.high[2], sums.low[2], unit),
            wave_value(sums.high[3], sums.low[3], unit),
        );
        var squares = shared_squares[0];
        let carry = squares.y >> DIGIT_BITS;
        squares += vec2<i32>(carry, -(carry << DIGIT_BITS));
        let square_sum = (f32(squares.x) + f32(squares.y) / DIGIT) * scale * scale;
        store_structure(g, re, im, square_sum);
    }
}

// Force and energy of a unit charge, and the virial of all particles together
struct Reciprocal {
    field: vec4<f32>,
    virial: f32,
};

fn reciprocal_at(id: u32) -> Reciprocal {
    let site = sites[id];
    // The force along the outer axes and the one along the inner axis. The members enter with their
    // whole inner component. Sums of the common part n and of the offsets i + 1 on their own would
    // be hundreds of times larger than their total, which would keep too few digits.
    let axis = select(vec3<i32>(0, 1, 0), vec3<i32>(0, 0, 1), is_3d());
    var force = vec3<f32>(0.0);
    var inner = 0.0;
    var energy = 0.0;
    var virial = 0.0;
    for (var g = 0u; g < arrayLength(&waves); g += 1u) {
        let n = waves[g].n.xyz;
        let e = group_phases(n, site);
        let re_low = structure[g].re[0];
        let re_high = structure[g].re[1];
        let im_low = structure[g].im[0];
        let im_high = structure[g].im[1];
        energy += dot(re_low, e.cos_low) + dot(im_low, e.sin_low);
        energy += dot(re_high, e.cos_high) + dot(im_high, e.sin_high);
        virial += structure[g].virial.x;
        let across_low = re_low * e.sin_low - im_low * e.cos_low;
        let across_high = re_high * e.sin_high - im_high * e.cos_high;
        let high = dot(across_high, vec4<f32>(1.0));
        force += vec3<f32>(n * (1 - axis)) * (dot(across_low, vec4<f32>(1.0)) + high);
        let along = MEMBERS + f32(dot(n, axis));
        inner += dot(across_low + across_high, along) + 4.0 * high;
    }
    force += inner * vec3<f32>(axis);
    force *= 2.0 * wave_unit();
    energy += site.charge * bitcast<f32>(waves[0].n.w);
    return Reciprocal(vec4<f32>(force, energy), virial);
}

// Only the total virial is ever used, so every particle carries an equal share of the sum.
fn virial_share(start: f32, virial: f32, charge: f32) -> f32 {
    let own_virial = charge * charge * bitcast<f32>(waves[1].n.w);
    return start + virial / f32(uniforms.counts.x) + own_virial;
}

@compute @workgroup_size(64, 1, 1)
fn kspace_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let part = reciprocal_at(id);
    let charge = sites[id].charge;
    var seed = vec4<f32>(0.0);
    var seed_virial = 0.0;
    if (uniforms.flags.y != 0u) {
        // The three-body pass has run before.
        seed = particles_out[id].force_pot;
        seed_virial = particles_out[id].pos_radius.x;
    }
    particles_out[id].force_pot = seed + charge * part.field;
    particles_out[id].pos_radius.x = virial_share(seed_virial, part.virial, charge);
}

@compute @workgroup_size(64, 1, 1)
fn kspace_seeds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) { return; }
    let part = reciprocal_at(id);
    let charge = sites[id].charge;
    seeds[id] = charge * part.field;
    virial_out[id] = virial_share(0.0, part.virial, charge);
}

const STRESS_SLOTS: u32 = 64u;
var<workgroup> group_sum: array<KspaceTensor, 64>;

// Adds the reciprocal part to the pressure tensor that `stress_reduce` has just written. The
// derivative of the weight along k follows from the weights of the energy and of the virial.
@compute @workgroup_size(64, 1, 1)
fn kspace_stress(@builtin(local_invocation_index) lid: u32) {
    let dimensions = select(2.0, 3.0, is_3d());
    let isotropic = vec3<f32>(1.0, 1.0, select(0.0, 1.0, is_3d()));
    let axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), is_3d());
    let unit = wave_unit();
    var total = KspaceTensor(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var g = lid; g < arrayLength(&waves); g += 64u) {
        for (var i = 0u; i < 8u; i += 1u) {
            let half = i / 4u;
            let lane = i % 4u;
            let re = structure[g].re[half][lane];
            let im = structure[g].im[half][lane];
            let energy = waves[g].energy[half][lane];
            // Members with a vanishing weight contribute nothing, and must not be divided by.
            let weighted = abs(energy) > 1e-37;
            let rho = vec2<f32>(re, im) / select(1.0, energy, weighted);
            let square = select(0.0, dot(rho, rho), weighted);
            let virial = waves[g].virial[half][lane];
            let k = unit * (vec3<f32>(waves[g].n.xyz) + f32(i + 1u) * axis);
            let k2 = dot(k, k);
            let along = select(0.0, (virial - dimensions * energy) / max(k2, 1e-20), k2 > 1e-20);
            total.diagonal += vec4<f32>(square * (energy * isotropic + along * k * k), 0.0);
            total.shear += vec4<f32>(square * along * k.xxy * k.yzz, 0.0);
        }
    }
    if (lid == 0u) {
        let own_virial = structure[0].virial.y * bitcast<f32>(waves[1].n.w);
        total.diagonal += vec4<f32>(own_virial / dimensions * isotropic, 0.0);
    }
    group_sum[lid] = total;
    workgroupBarrier();
    for (var half = 32u; half > 0u; half = half >> 1u) {
        if (lid < half) {
            group_sum[lid].diagonal += group_sum[lid + half].diagonal;
            group_sum[lid].shear += group_sum[lid + half].shear;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let slot = uniforms.modes.z % STRESS_SLOTS;
        series[slot].diagonal += group_sum[0].diagonal;
        series[slot].shear += group_sum[0].shear;
    }
}
