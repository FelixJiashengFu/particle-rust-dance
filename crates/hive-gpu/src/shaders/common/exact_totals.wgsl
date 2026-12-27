// Sums of four values over all particles that do not depend on the storage order. Every value is
// taken apart into signed digits of 22 bits, and the digits are added up as integers, first in
// workgroups of 256 particles. The including shader declares how many DIGITS there are.

struct Totals {
    // Most significant digit first
    digits: array<vec4<i32>, DIGITS>,
};

// Weight of the first digit. Each of the others weighs 2^22 times less than the one before.
const TOP: f32 = 67108864.0;             // 2^26
const TOP_INVERSE: f32 = 1.4901161193847656e-8;
const RADIX: f32 = 4194304.0;            // 2^22
const LARGEST: f32 = 140737488355328.0;  // 2^47
const GROUP: u32 = 256u;
const LANES: u32 = 64u;

var<workgroup> group_digits: array<atomic<i32>, 4 * DIGITS>;

fn add_to_group(totals: Totals) {
    for (var d = 0u; d < DIGITS; d += 1u) {
        for (var k = 0u; k < 4u; k += 1u) {
            atomicAdd(&group_digits[4u * d + k], totals.digits[d][k]);
        }
    }
}

// Moves what a digit holds beyond half a unit of the next one there.
fn settled(totals: Totals) -> Totals {
    var out = totals;
    for (var d = DIGITS - 1u; d > 0u; d -= 1u) {
        let carry = (out.digits[d] + vec4<i32>(2097152)) >> vec4<u32>(22u);
        out.digits[d] -= carry << vec4<u32>(22u);
        out.digits[d - 1u] += carry;
    }
    return out;
}

fn group_total() -> Totals {
    var out = Totals();
    for (var d = 0u; d < DIGITS; d += 1u) {
        for (var k = 0u; k < 4u; k += 1u) {
            out.digits[d][k] = atomicLoad(&group_digits[4u * d + k]);
        }
    }
    return settled(out);
}

fn digits_of(value: vec4<f32>) -> Totals {
    var out = Totals();
    var rest = clamp(value, vec4<f32>(-LARGEST), vec4<f32>(LARGEST));
    // Multiplications by powers of two are exact, and so are the differences.
    var weight = TOP;
    var inverse = TOP_INVERSE;
    for (var d = 0u; d < DIGITS; d += 1u) {
        let digit = round(rest * inverse);
        out.digits[d] = vec4<i32>(digit);
        rest -= digit * weight;
        weight *= 1.0 / RADIX;
        inverse *= RADIX;
    }
    return out;
}

// The value of settled digits, the smallest ones first.
fn value_of(total: Totals) -> vec4<f32> {
    var value = vec4<f32>(total.digits[DIGITS - 1u]);
    for (var d = DIGITS - 1u; d > 0u; d -= 1u) {
        value = value / RADIX + vec4<f32>(total.digits[d - 1u]);
    }
    return value * TOP;
}
