// Sums whose result does not depend on the order of the terms.
//
// A term is split into a multiple of one unit and a multiple of 2^-22 units, both rounded to
// nearest, and the two are added up as integers. Integer addition is associative, so that neither
// the storage order nor the way a neighbor was found changes a bit. Rounding to nearest treats x
// and -x alike, and the forces of a pair cancel exactly. The CPU engine does the same with 64-bit
// integers in cpu_sim/exact.rs. Integer force sums on GPUs go back to Le Grand, Goetz and Walker,
// Comput. Phys. Commun. 184, 374 (2013), doi:10.1016/j.cpc.2012.09.022. This is an independent
// implementation.

const DIGIT: f32 = 4194304.0; // 2^22
const DIGIT_BITS: u32 = 22u;
// Terms must stay within this many units, 2^18. The upper digit then has room for eight thousand
// partners that all push the same way at the cap, as in the CPU engine.
const LARGEST_TERM: f32 = 262144.0;
// Adding 1.5 * 2^23 to an integer of up to 22 bits and a sign leaves it in the mantissa, which is
// cheaper than a conversion. The bit pattern of the constant itself is taken off later.
const TO_BITS: f32 = 12582912.0;
const ZERO_BITS: u32 = 0x4b400000u;
// Rows and stretches are read in pieces of this size. The lower digits of so many terms fit into
// 32 bits.
const PIECE: u32 = 512u;

// Adds a third digit to energies and virials. Their first unit follows from the largest force that
// is allowed, and two digits are too coarse for models with small energies, such as a metal in
// electronvolts. The force pass of a simple fluid takes a tenth longer with it, so compute/list_plan.rs
// asks for it only where it matters.
override FINE_SCALARS: bool = false;

struct PairSums {
    force_high: vec3<u32>,
    force_low: vec3<u32>,
    // Energy and virial
    scalar_high: vec2<u32>,
    scalar_low: vec2<u32>,
    scalar_rest: vec2<u32>,
};

fn add_pair(sums: ptr<function, PairSums>, force: vec3<f32>, scalars: vec2<f32>) {
    let f = clamp(force, vec3<f32>(-LARGEST_TERM), vec3<f32>(LARGEST_TERM));
    let f_high = round(f);
    (*sums).force_high += bitcast<vec3<u32>>(f_high + TO_BITS);
    (*sums).force_low += bitcast<vec3<u32>>((f - f_high) * DIGIT + TO_BITS);
    let s = clamp(scalars, vec2<f32>(-LARGEST_TERM), vec2<f32>(LARGEST_TERM));
    let s_high = round(s);
    (*sums).scalar_high += bitcast<vec2<u32>>(s_high + TO_BITS);
    if (FINE_SCALARS) {
        let below = (s - s_high) * DIGIT;
        let s_low = round(below);
        (*sums).scalar_low += bitcast<vec2<u32>>(s_low + TO_BITS);
        (*sums).scalar_rest += bitcast<vec2<u32>>((below - s_low) * DIGIT + TO_BITS);
    } else {
        (*sums).scalar_low += bitcast<vec2<u32>>((s - s_high) * DIGIT + TO_BITS);
    }
}

// Takes off the bit patterns of the last `terms` additions and moves what the lower digit holds
// beyond half a unit to the upper one. The value of the sum decides the digits then, whatever the
// pieces were.
fn settle_sums(sums: ptr<function, PairSums>, terms: u32) {
    let bias = terms * ZERO_BITS;
    let half = i32(1u << (DIGIT_BITS - 1u));
    let f_low = bitcast<vec3<i32>>((*sums).force_low - bias);
    let f_carry = (f_low + half) >> vec3<u32>(DIGIT_BITS);
    (*sums).force_high += bitcast<vec3<u32>>(f_carry) - bias;
    (*sums).force_low = bitcast<vec3<u32>>(f_low - (f_carry << vec3<u32>(DIGIT_BITS)));
    var s_low = bitcast<vec2<i32>>((*sums).scalar_low - bias);
    if (FINE_SCALARS) {
        let rest = bitcast<vec2<i32>>((*sums).scalar_rest - bias);
        let carry = (rest + half) >> vec2<u32>(DIGIT_BITS);
        s_low += carry;
        (*sums).scalar_rest = bitcast<vec2<u32>>(rest - (carry << vec2<u32>(DIGIT_BITS)));
    }
    let s_carry = (s_low + half) >> vec2<u32>(DIGIT_BITS);
    (*sums).scalar_high += bitcast<vec2<u32>>(s_carry) - bias;
    (*sums).scalar_low = bitcast<vec2<u32>>(s_low - (s_carry << vec2<u32>(DIGIT_BITS)));
}

fn force_units(sums: PairSums) -> vec3<f32> {
    return vec3<f32>(bitcast<vec3<i32>>(sums.force_high))
        + vec3<f32>(bitcast<vec3<i32>>(sums.force_low)) / DIGIT;
}

fn scalar_units(sums: PairSums) -> vec2<f32> {
    var low = vec2<f32>(bitcast<vec2<i32>>(sums.scalar_low));
    if (FINE_SCALARS) { low += vec2<f32>(bitcast<vec2<i32>>(sums.scalar_rest)) / DIGIT; }
    return vec2<f32>(bitcast<vec2<i32>>(sums.scalar_high)) + low / DIGIT;
}
