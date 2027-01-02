// Drift, boundaries, the velocity kick and global statistics on device.
GPU float add_carry(float a, float d, float &e) {
    float b = __fadd_rn(d, e);
    if (fabsf(a) < fabsf(b)) {
        float t = a;
        a = b;
        b = t;
    }
    float sum = __fadd_rn(a, b);
    e = __fsub_rn(b, __fsub_rn(sum, a));
    return sum;
}
GPU void bound(float &x, float &v, float &continuous, float &e, float &ec, float w, U32 type, bool comp) {
    w = fmaxf(w, 1.e-3f);
    if (type == 0) {
        if (comp && x >= 0.f && x < w)
            return;
        if (comp && x < 0.f && x >= -w) {
            float t = __fadd_rn(x, w);
            e = __fadd_rn(e, __fsub_rn(x, __fsub_rn(t, w)));
            x = t < w ? t : 0.f;
        } else if (comp && x >= w && x - w < w)
            x -= w;
        else
            x = wrap(x, w);
    } else {
        float old = x;
        if (type == 2) {
            if (x <= 0.f || x >= w) {
                float phase = fabsf(x);
                if (phase >= 2.f * w)
                    phase = fmodf(phase, 2.f * w);
                bool odd = phase >= w;
                x = odd ? w - (phase - w) : phase;
                v = odd ? -fabsf(v) : fabsf(v);
            }
            x = clip(x, 1.e-5f, w - 1.e-5f);
        } else
            x = clip(x, 1.e-4f, fmaxf(w - 1.e-4f, 1.e-4f));
        continuous = x;
        if (old != x)
            e = 0.f;
        ec = e;
    }
}
GPU V shift_particle(V &v, float dt, float inv, F field, float charge) {
    if (charge == 0.f)
        return v * dt;
    V t = xyz(field) * (charge * 0.5f * dt * inv);
    float scale = 1.f / fmaxf(1.f, fmaxf(fabsf(t.x), fmaxf(fabsf(t.y), fabsf(t.z))));
    V axis = t * scale;
    V old = v;
    v = old + cross(old * scale + cross(old, axis), axis) * (2.f / (scale * scale + dot(axis, axis)));
    return (old + v) * (0.5f * dt);
}
GPU void move(System *q, Particle &p, U32 id, const Uniform &u) {
    float inv = p.vel.w, dt = u.step.x, vmax = fmaxf(1.e-3f, u.step.y);
    V old = xyz(p.pos), v = xyz(p.vel), f = xyz(p.force);
    bool comp = (u.flags.z & SIM_FLAG_COMPENSATED_DRIFT) != 0,
         rotate = (u.flags.z & SIM_FLAG_MAGNETIC_ROTATION) != 0;
    V x = comp ? v3(0, 0, 0) : old;
    if (!u.count.z) {
        v.z = 0;
        f.z = 0;
    }
    if (u.modes.x == 3) {
        // FIRE's adaptive coefficients come from the same state machine as
        // hive-core. Only the per-particle push and capped drift happen here.
        x = x - v * u.dynamics.w;
        v = v * u.dynamics.x + f * u.dynamics.y;
        V step = v * u.dynamics.z;
        V capped = limit(step, u.thermo.z);
        if (u.dynamics.z > 0.f && (step.x != capped.x || step.y != capped.y || step.z != capped.z))
            v = capped / u.dynamics.z;
        x = x + capped;
    } else if (u.modes.x == 2) {
        x = x + limit(f * (inv * dt), fminf(vmax * dt, u.thermo.z));
        v = v3(0, 0, 0);
    } else {
        v = v + (f * (0.5f * dt)) * inv;
        F field = rotate ? q->species[p.meta.x].magnetic : make_float4(0, 0, 0, 0);
        float rot_charge = rotate ? species_magnetic_rotation_charge(q->species[p.meta.x]) : 0.f;
        if (u.modes.x == 1) {
            v = limit(v, vmax);
            x = x + shift_particle(v, 0.5f * dt, inv, field, rot_charge);
            v = langevin(u, v, inv, p.meta.y, 0);
            x = x + shift_particle(v, 0.5f * dt, inv, field, rot_charge);
        } else
            x = x + shift_particle(v, dt, inv, field, rot_charge);
    }
    V y = xyz(q->aux[id]);
    V e = v3(0, 0, 0), ec = e;
    U32 wrapped_idx = aux_wrapped_residual_index(u.count.x, id);
    U32 unwrapped_idx = aux_unwrapped_residual_index(u.count.x, id);
    if (comp) {
        e = xyz(q->aux[wrapped_idx]);
        ec = xyz(q->aux[unwrapped_idx]);
        y = v3(add_carry(y.x, x.x, ec.x), add_carry(y.y, x.y, ec.y), add_carry(y.z, x.z, ec.z));
        x = v3(add_carry(old.x, x.x, e.x), add_carry(old.y, x.y, e.y), add_carry(old.z, x.z, e.z));
    } else
        y = y + (x - old);
    bound(x.x, v.x, y.x, e.x, ec.x, u.box.x, u.count.w, comp);
    bound(x.y, v.y, y.y, e.y, ec.y, u.box.y, u.count.w, comp);
    if (u.count.z)
        bound(x.z, v.z, y.z, e.z, ec.z, u.box.z, u.count.w, comp);
    else
        x.z = y.z = v.z = e.z = ec.z = 0.f;
    if (comp) {
        q->aux[wrapped_idx] = v4(e, 0);
        q->aux[unwrapped_idx] = v4(ec, 0);
    }
    if (!sane(x) || !sane(v) || !sane(y))
        atomicOr(q->total + 1, 1u);
    p.pos = v4(x, p.pos.w);
    p.vel = v4(v, inv);
    q->aux[id] = v4(y, q->aux[id].w);
}
GPU void kick(System *q, U32 id, const Uniform &u, V f, float pe, float vir, U32 only) {
    if (u.modes.x == 3)
        only = 1;
    Particle &p = q->p[id];
    V v = xyz(p.vel);
    float mass = 1.f / fmaxf(p.vel.w, 1.e-6f);
    if (!only && u.flags.x && u.brush.w > 1.e-4f) {
        V d = delta(xyz(p.pos), xyz(u.brush), u);
        float d2 = dot(d, d);
        if (d2 < u.brush.w * u.brush.w) {
            float dist = sqrtf(fmaxf(d2, 1.e-6f));
            float a = u.tool.w * (1.f - dist / u.brush.w);
            if (u.flags.x == 1)
                f = f - (d / dist) * (a * mass);
            if (u.flags.x == 2)
                f = f + (d / dist) * (a * mass);
            if (u.flags.x == 3) {
                V axis = xyz(u.tool);
                axis = (!u.count.z || dot(axis, axis) < 1.e-6f) ? v3(0, 0, 1)
                                                                : axis * rsqrtf(dot(axis, axis));
                f = f + cross(axis, d / dist) * (a * mass);
            }
            if (u.flags.x == 4)
                v = v + random3(u, p.meta.y, 0x41c64e6du) * (a * sqrtf(fmaxf(u.step.x, 1.e-5f)) * .4f);
            if (u.flags.x == 5)
                v = v * (1.f - clip(a * u.step.x * 2.f, 0.f, .95f));
        }
    }
    if (!u.count.z)
        f.z = 0.f;
    if (!sane(f) || !isfinite(pe) || !isfinite(vir))
        atomicOr(q->total + 1, 2u);
    f = limit(f, fmaxf(u.step.z, 1.e-3f));
    if (!only) {
        v = (u.modes.x == 2) ? v3(0, 0, 0) : v + (f * (0.5f * u.step.x)) * p.vel.w;
        if (!u.count.z)
            v.z = 0;
        p.vel = v4(limit(v, fmaxf(u.step.y, 1.e-3f)), p.vel.w);
    }
    p.force = v4(f, pe);
    q->virial[id] = vir;
}
KERNEL(totals) {
    const Uniform &u = q->steps[slot];
    U32 lane = threadIdx.x;
    __shared__ F partial[256];
    F s = make_float4(0, 0, 0, 0);
    for (U32 i = lane; i < u.count.x; i += blockDim.x) {
        Particle p = q->p[i];
        if (option == 2) {
            float m = 1.f / p.vel.w;
            s.x += m * p.vel.x;
            s.y += m * p.vel.y;
            s.z += m * p.vel.z;
            s.w += m;
            continue;
        }
        float v2 = dot(xyz(p.vel), xyz(p.vel));
        s.x += v2;
        s.y += .5f * v2 / p.vel.w;
        s.z += p.force.w;
        s.w += q->virial[i];
    }
    partial[lane] = s;
    __syncthreads();
    for (U32 step = blockDim.x / 2; step; step >>= 1) {
        if (lane < step) {
            F a = partial[lane + step];
            s.x += a.x;
            s.y += a.y;
            s.z += a.z;
            s.w += a.w;
            partial[lane] = s;
        }
        __syncthreads();
    }
    if (lane)
        return;
    if (option == 2) {
        V mean = s.w > 0.f ? xyz(s) / s.w : v3(0, 0, 0);
        float gained = dot(mean, mean * (.5f * s.w) - xyz(s));
        F book = q->stats[2];
        book.z = add_carry(book.z, gained, book.w);
        q->stats[2] = book;
        q->stats[3] = v4(mean, 0.f);
        return;
    }
    q->stats[0] = s;
    if (!option)
        return;
    F state = q->stats[1];
    float target = fmaxf(0.f, u.thermo.x), strength = fmaxf(0.f, u.thermo.y), dt = u.step.x;
    float n = float(max(u.count.x, 1u));
    state.y = 1.f;
    if (u.modes.y == 1 && strength > 0) {
        float ratio = target / fmaxf(s.x / n, .1f);
        state.y = sqrtf(fmaxf(1.f + dt * strength * (ratio - 1.f), .01f));
    } else if (u.modes.y == 3) {
        float dim = u.count.z ? 3.f : 2.f, kt = target / dim, dof = dim * n;
        float inertia = fmaxf(dof * fmaxf(kt, .05f) * 10.f, 1.f);
        state.x = clip(state.x + dt * ((2.f * s.y - dof * kt) / inertia), -10.f, 10.f);
        state.y = expf(clip(-state.x * dt, -.5f, .5f));
    } else if (u.modes.y == 4) {
        // Canonical stochastic rescaling. The step-specific draw comes from
        // hive-core. Keep the small change separate from one.
        float d =
            s.y > 0.f ? fmaxf(u.dynamics.y / s.y - u.dynamics.x + u.dynamics.z / sqrtf(s.y), -1.f) : 0.f;
        if (!isfinite(d))
            d = 0.f;
        state.y = d / (1.f + sqrtf(1.f + d));
        F book = q->stats[2];
        book.x = add_carry(book.x, d * s.y, book.y);
        q->stats[2] = book;
    }
    q->stats[1] = state;
}
KERNEL(bath) {
    U32 id = tid();
    const Uniform &u = q->steps[slot];
    if (id >= u.count.x)
        return;
    Particle &p = q->p[id];
    V v = xyz(p.vel);
    if (option == 2) {
        p.vel = v4(v - xyz(q->stats[3]), p.vel.w);
        return;
    }
    if (u.modes.y == 2)
        v = langevin(u, v, p.vel.w, p.meta.y, 0x517cc1b7u);
    else if (u.modes.y == 4)
        v = v + v * q->stats[1].y;
    else
        v = v * q->stats[1].y;
    if (!u.count.z)
        v.z = 0.f;
    p.vel = v4(limit(v, fmaxf(1.e-3f, u.step.y)), p.vel.w);
}
