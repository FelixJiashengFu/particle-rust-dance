GPU void wall(float x, float size, const Uniform &u, float &f, float &pe) {
    VF a = wca(fmaxf(x, -.09f) + .1f, u.wall.x, u.wall.y);
    VF b = wca(fmaxf(size - x, -.09f) + .1f, u.wall.x, u.wall.y);
    f += clip(a.f, -u.step.z, u.step.z) - clip(b.f, -u.step.z, u.step.z);
    pe += a.e + b.e;
}
// Individual species force bitflags; must match crates/hive-core/src/gpu_flags.rs.
enum IndivFlag : U32 {
    INDIV_GRAVITY = 1,
    INDIV_ELECTRIC = 2,
    INDIV_MAGNETIC = 4,
    INDIV_VORTEX = 8,
    INDIV_HARMONIC_TRAP = 16
};
GPU void fields(const Species &a, const Uniform &u, V x, V v, V &f, float &pe) {
    U32 mask = U32(a.convert.y);
    float charge = fabsf(a.phys.w) > 1.e-6f ? a.phys.w : 1.f;
    if (mask & INDIV_GRAVITY) {
        V g = xyz(a.gravity) * a.phys.y;
        f = f + g;
        pe -= dot(g, x);
    }
    if (mask & INDIV_ELECTRIC) {
        V e = xyz(a.electric) * charge;
        f = f + e;
        pe -= dot(e, x);
    }
    if (mask & INDIV_MAGNETIC)
        f = f + cross(v, xyz(a.magnetic)) * charge;
    if (mask & INDIV_VORTEX) {
        V d = x - xyz(a.vortex);
        d.z = 0;
        float inv = rsqrtf(fmaxf(dot(d, d), 1.f));
        f = f + v3(-d.y, d.x, 0) * (a.vortex.w * inv) - d * (a.gravity.w * inv);
    }
    if (mask & INDIV_HARMONIC_TRAP) {
        V d = x - xyz(a.trap);
        if (!u.count.z)
            d.z = 0;
        f = f - d * a.trap.w;
        pe += .5f * a.trap.w * dot(d, d);
    }
    if (u.count.w == 1) {
        wall(x.x, u.box.x, u, f.x, pe);
        wall(x.y, u.box.y, u, f.y, pe);
        if (u.count.z)
            wall(x.z, u.box.z, u, f.z, pe);
    }
}
KERNEL(forces) {
    U32 i = tid();
    const Uniform &u = q->steps[slot];
    if (i >= u.count.x)
        return;
    const Particle &a = q->p[i];
    V x = xyz(a.pos);
    U32 t = a.meta.x;
    bool has_extra = u.flags.y || q->waves;
    F extra = has_extra ? q->extra[i] : make_float4(0, 0, 0, 0);
    V f = xyz(extra);
    float pe = extra.w + q->species[t].rate.y, vir = has_extra ? q->virial[i] : 0.f;
    const Pair &same = q->pairs[t * (u.count.y + 1)];
    float slope = __uint_as_float(a.meta.w);
    if ((same.meta.x & METAL) && slope < 0.f)
        pe += .5f * same.tb.x * (same.tb.x / slope);
    neighbors(q, u, x, 0, 1, [&](U32 j) {
        const Particle &b = q->p[j];
        const Pair &entry = q->pairs[t * u.count.y + b.meta.x];
        if (!entry.meta.x)
            return;
        V d = delta(x, xyz(b.pos), u);
        float r2 = dot(d, d);
        if (r2 < 1.e-10f || (entry.morse.w > 0.f && r2 >= entry.morse.w))
            return;
        float r = sqrtf(r2);
        float response = slope + __uint_as_float(b.meta.w);
        VF vf = radial(entry, r, q->aux[i].w, q->aux[j].w, response, u.step.z);
        f = f + (d / r) * vf.f;
        pe += .5f * vf.e;
        vir += .5f * r * vf.f;
    });
    fields(q->species[t], u, x, xyz(a.vel), f, pe);
    kick(q, i, u, f, pe, vir, option);
}

// Homogeneous force-shifted LJ fluid. The statically selected team size is a
// divisor of a warp, the last active team is always complete.
template <int TEAM> GPU void fluid(System *q, const Uniform &u, U32 only) {
    U32 i = tid() / TEAM, lane = threadIdx.x % TEAM;
    if (i >= u.count.x)
        return;
    V x = xyz(q->p[i].pos), f = v3(0, 0, 0);
    float pe = 0.f, vir = 0.f;
    F lj0 = q->pairs[0].lj;
    float rc = q->pairs[0].harm.z;
    VF edge = lj(rc, lj0.x, lj0.y);
    neighbors(q, u, x, lane, TEAM, [&](U32 j) {
        V d = delta(x, xyz(q->p[j].pos), u);
        float r2 = dot(d, d);
        if (r2 < 1.e-10f || r2 >= rc * rc)
            return;
        float r = sqrtf(r2);
        VF vf = lj_sf(r, lj0.x, lj0.y, rc, edge);
        float fr = clip(vf.f, -u.step.z, u.step.z);
        f = f + (d / r) * fr;
        pe += .5f * vf.e;
        vir += .5f * r * fr;
    });
    if (TEAM > 1) {
        U32 mask = ((1u << TEAM) - 1u) << ((threadIdx.x & 31u) - lane);
#pragma unroll
        for (int width = TEAM / 2; width; width /= 2) {
            f.x += __shfl_down_sync(mask, f.x, width, TEAM);
            f.y += __shfl_down_sync(mask, f.y, width, TEAM);
            f.z += __shfl_down_sync(mask, f.z, width, TEAM);
            pe += __shfl_down_sync(mask, pe, width, TEAM);
            vir += __shfl_down_sync(mask, vir, width, TEAM);
        }
    }
    if (!lane)
        kick(q, i, u, f, pe, vir, only);
}
KERNEL(fluid_1) {
    fluid<1>(q, q->steps[slot], option);
}
KERNEL(fluid_4) {
    fluid<4>(q, q->steps[slot], option);
}
KERNEL(fluid_8) {
    fluid<8>(q, q->steps[slot], option);
}
KERNEL(fluid_16) {
    fluid<16>(q, q->steps[slot], option);
}
