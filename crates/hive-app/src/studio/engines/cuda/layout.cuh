// Particle/Dance CUDA backend. Corresponds to the public hive-core GPU records.
using U32 = unsigned int;
using V = float3;
using F = float4;
using I = uint4;
#define GPU __device__ __forceinline__
#define KERNEL(name) extern "C" __global__ void name(System *q, U32 slot, U32 option)
struct Particle {
    F pos, vel, force;
    I meta;
};
struct Species {
    F color, phys;
    int4 convert;
    F rate, gravity, electric, magnetic, vortex, trap;
};
struct Pair {
    I meta;
    F lj, morse, ta, tb, yuk, harm, mie, buck, gauss, sw2, sw3, swa, bond, color, coul;
};
struct Uniform {
    I grid, count, modes, flags;
    F box, step, thermo, wall, brush, tool, dynamics;
};
struct Wave {
    double x, y, z, energy, virial, self_e, self_v, pad;
};
struct System {
    Particle *p;
    F *aux;
    Pair *pairs;
    Species *species;
    F *triplets;
    int *heads, *next;
    U32 *order;
    uint2 *ranges;
    U32 *total;
    float *virial;
    F *stats;
    Uniform *steps;
    F *extra;
    Wave *waves;
    double2 *density;
};
static_assert(sizeof(Particle) == 64 && sizeof(Species) == 144 && sizeof(Pair) == 256,
              "hive-core layout");
static_assert(sizeof(Uniform) == 176 && sizeof(Wave) == 64 && sizeof(System) == 16 * 8, "uniform layout");
#define CHECK_OFFSET(T, field, expected) \
    static_assert(__INTADDR__(&(((T *)0)->field)) == (expected), "ABI offset mismatch: " #T "." #field)
CHECK_OFFSET(Particle, pos, 0);
CHECK_OFFSET(Particle, vel, 16);
CHECK_OFFSET(Particle, force, 32);
CHECK_OFFSET(Particle, meta, 48);
CHECK_OFFSET(Species, color, 0);
CHECK_OFFSET(Species, phys, 16);
CHECK_OFFSET(Species, convert, 32);
CHECK_OFFSET(Species, rate, 48);
CHECK_OFFSET(Species, gravity, 64);
CHECK_OFFSET(Species, electric, 80);
CHECK_OFFSET(Species, magnetic, 96);
CHECK_OFFSET(Species, vortex, 112);
CHECK_OFFSET(Species, trap, 128);
CHECK_OFFSET(Pair, meta, 0);
CHECK_OFFSET(Pair, lj, 16);
CHECK_OFFSET(Pair, morse, 32);
CHECK_OFFSET(Pair, ta, 48);
CHECK_OFFSET(Pair, tb, 64);
CHECK_OFFSET(Pair, yuk, 80);
CHECK_OFFSET(Pair, harm, 96);
CHECK_OFFSET(Pair, mie, 112);
CHECK_OFFSET(Pair, buck, 128);
CHECK_OFFSET(Pair, gauss, 144);
CHECK_OFFSET(Pair, sw2, 160);
CHECK_OFFSET(Pair, sw3, 176);
CHECK_OFFSET(Pair, swa, 192);
CHECK_OFFSET(Pair, bond, 208);
CHECK_OFFSET(Pair, color, 224);
CHECK_OFFSET(Pair, coul, 240);
CHECK_OFFSET(Uniform, grid, 0);
CHECK_OFFSET(Uniform, count, 16);
CHECK_OFFSET(Uniform, modes, 32);
CHECK_OFFSET(Uniform, flags, 48);
CHECK_OFFSET(Uniform, box, 64);
CHECK_OFFSET(Uniform, step, 80);
CHECK_OFFSET(Uniform, thermo, 96);
CHECK_OFFSET(Uniform, wall, 112);
CHECK_OFFSET(Uniform, brush, 128);
CHECK_OFFSET(Uniform, tool, 144);
CHECK_OFFSET(Uniform, dynamics, 160);
CHECK_OFFSET(Wave, x, 0);
CHECK_OFFSET(Wave, y, 8);
CHECK_OFFSET(Wave, z, 16);
CHECK_OFFSET(Wave, energy, 24);
CHECK_OFFSET(Wave, virial, 32);
CHECK_OFFSET(Wave, self_e, 40);
CHECK_OFFSET(Wave, self_v, 48);
CHECK_OFFSET(Wave, pad, 56);
CHECK_OFFSET(System, p, 0);
CHECK_OFFSET(System, aux, 8);
CHECK_OFFSET(System, pairs, 16);
CHECK_OFFSET(System, species, 24);
CHECK_OFFSET(System, triplets, 32);
CHECK_OFFSET(System, heads, 40);
CHECK_OFFSET(System, next, 48);
CHECK_OFFSET(System, order, 56);
CHECK_OFFSET(System, ranges, 64);
CHECK_OFFSET(System, total, 72);
CHECK_OFFSET(System, virial, 80);
CHECK_OFFSET(System, stats, 88);
CHECK_OFFSET(System, steps, 96);
CHECK_OFFSET(System, extra, 104);
CHECK_OFFSET(System, waves, 112);
CHECK_OFFSET(System, density, 120);
#undef CHECK_OFFSET

GPU V v3(float a, float b, float c) {
    return make_float3(a, b, c);
}
GPU V xyz(F p) {
    return v3(p.x, p.y, p.z);
}
GPU F v4(V p, float w) {
    return make_float4(p.x, p.y, p.z, w);
}
GPU V operator+(V a, V b) {
    return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}
GPU V operator-(V a, V b) {
    return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}
GPU V operator*(V a, float b) {
    return v3(a.x * b, a.y * b, a.z * b);
}
GPU V operator/(V a, float b) {
    return v3(a.x / b, a.y / b, a.z / b);
}
GPU float dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
GPU V cross(V a, V b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
GPU bool sane(V a) {
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z);
}
GPU float clip(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}
GPU V limit(V a, float cap) {
    if (!sane(a))
        return v3(0, 0, 0);
    float m = fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z)));
    if (m < 0.57f * cap)
        return a;
    V scaled = a / m;
    float d = sqrtf(dot(scaled, scaled));
    return d * m > cap ? (scaled / d) * cap : a;
}
GPU U32 tid() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}
GPU U32 pcg(U32 x) {
    U32 a = x * 747796405u + 2891336453u;
    U32 b = ((a >> ((a >> 28u) + 4u)) ^ a) * 277803737u;
    return (b >> 22u) ^ b;
}
GPU float random01(U32 a) {
    return float(pcg(a)) * 0x1p-32f;
}
GPU float2 gaussian(U32 a, U32 b) {
    float size = sqrtf(-2.f * logf(clip(random01(a), 1e-6f, .999999f)));
    float s, c;
    sincosf(6.28318530718f * random01(b), &s, &c);
    return make_float2(size * c, size * s);
}
GPU V random3(const Uniform &u, U32 id, U32 salt) {
    U32 a = pcg(id ^ (u.modes.z * 747796405u) ^ u.modes.w ^ salt), b = pcg(a ^ 0x9e3779b9u);
    U32 c = pcg(b ^ 0x85ebca6bu), d = pcg(c ^ 0xc2b2ae35u);
    float2 xy = gaussian(a, b);
    return v3(xy.x, xy.y, u.count.z ? gaussian(c, d).x : 0.f);
}
GPU V langevin(const Uniform &u, V vel, float inv, U32 id, U32 salt) {
    float c = expf(-clip(u.step.w * u.step.x, 0.f, 40.f));
    float kT = fmaxf(u.thermo.x, 0.f) / (u.count.z ? 3.f : 2.f);
    float s = sqrtf(fmaxf((1.f - c * c) * kT * inv, 0.f));
    return limit(vel * c + random3(u, id, salt) * s, fmaxf(u.step.y, 1.e-3f));
}
GPU float wrap(float a, float edge) {
    float v = a - nearbyintf(a / edge) * edge;
    return clip(v < 0.f ? v + edge : v, 0.f, fmaxf(edge - 1.e-6f, 0.f));
}
GPU float image(float a, float b, float edge, bool robust) {
    float d = a - b;
    float shift = nearbyintf(d / edge) * edge;
    if (robust && shift != 0.f) {
        float gap = (fabsf(shift) - fmaxf(a, b)) + fminf(a, b);
        return shift > 0.f ? -gap : gap;
    }
    return d - shift;
}
GPU V delta(V a, V b, const Uniform &u) {
    if (u.count.w)
        return v3(a.x - b.x, a.y - b.y, u.count.z ? a.z - b.z : 0.f);
    bool robust = (u.flags.z & 4u) != 0;
    return v3(image(a.x, b.x, u.box.x, robust), image(a.y, b.y, u.box.y, robust),
              u.count.z ? image(a.z, b.z, u.box.z, robust) : 0.f);
}
GPU int cell_axis(float p, float side, int n) {
    return max(0, min(n - 1, int(floorf(p / (side / float(n))))));
}
GPU int3 cell_of(V p, const Uniform &u) {
    return make_int3(cell_axis(p.x, u.box.x, u.grid.x), cell_axis(p.y, u.box.y, u.grid.y),
                     u.count.z ? cell_axis(p.z, u.box.z, u.grid.z) : 0);
}
GPU U32 linear_cell(int x, int y, int z, const Uniform &u) {
    return (U32(z) * u.grid.y + U32(y)) * u.grid.x + U32(x);
}
GPU int resolve(int a, int n, bool periodic) {
    if (a >= 0 && a < n)
        return a;
    return periodic ? (a < 0 ? n - 1 : 0) : -1;
}
// Small periodic boxes must visit each physical cell only once.
struct Stencil {
    int3 ctr, lo, hi;
    bool periodic;
    GPU Stencil(V pos, const Uniform &u) {
        ctr = cell_of(pos, u);
        periodic = (u.count.w == 0);
        lo = make_int3(-1, -1, -1);
        hi = make_int3(1, 1, 1);
        if (periodic && u.grid.x < 3) {
            lo.x = 0;
            hi.x = int(u.grid.x) - 1;
        }
        if (periodic && u.grid.y < 3) {
            lo.y = 0;
            hi.y = int(u.grid.y) - 1;
        }
        if (periodic && u.grid.z < 3) {
            lo.z = 0;
            hi.z = int(u.grid.z) - 1;
        }
        if (!u.count.z)
            lo.z = hi.z = 0;
    }
};
// Each visitor consumes one physical particle index. The same traversal works
// for scalar atoms, short teams of lanes, coordination sums and angular terms.
template <class Visit>
GPU void neighbors(System *q, const Uniform &u, V pos, U32 lane, U32 stride, const Visit &visit) {
    const Stencil st(pos, u);
    for (int dz = st.lo.z; dz <= st.hi.z; dz++) {
        int cz = resolve(st.ctr.z + dz, u.grid.z, st.periodic);
        if (cz < 0)
            continue;
        for (int dy = st.lo.y; dy <= st.hi.y; dy++) {
            int cy = resolve(st.ctr.y + dy, u.grid.y, st.periodic);
            if (cy < 0)
                continue;
            for (int dx = st.lo.x; dx <= st.hi.x; dx++) {
                int cx = resolve(st.ctr.x + dx, u.grid.x, st.periodic);
                if (cx < 0)
                    continue;
                uint2 span = q->ranges[linear_cell(cx, cy, cz, u)];
                for (U32 k = span.x + lane; k < span.y; k += stride)
                    visit(q->order[k]);
            }
        }
    }
}
