// Radial pair energy and outward force. Numeric bounds and the sign convention
// follow hive-core and the shared GPU pair table, in the simulator's own units.
struct VF {
    float e, f;
};
GPU VF lj(float r, float s, float eps) {
    float rr = fmaxf(r, 1.e-4f);
    float t = fminf(s / rr, 20.f), t2 = t * t, t6 = t2 * t2 * t2, t12 = t6 * t6;
    return {4.f * eps * (t12 - t6), 24.f * eps * (2.f * t12 - t6) / rr};
}
GPU VF lj_sf(float r, float s, float eps, float cut, VF edge) {
    if (cut > 0.f && r >= cut)
        return {0, 0};
    VF v = lj(r, s, eps);
    if (cut > 0.f) {
        v.e = v.e - edge.e + (r - cut) * edge.f;
        v.f -= edge.f;
    }
    return v;
}
GPU VF wca(float r, float s, float eps) {
    if (r >= 1.1224621f * s)
        return {0, 0};
    VF v = lj(r, s, eps);
    v.e += eps;
    return v;
}
GPU VF taper(float r, float on, float off) {
    if (r <= on)
        return {1, 0};
    if (r >= off)
        return {0, 0};
    float w = off - on, t = clip(fminf(r - on, off - r) / w, 0.f, .5f);
    float y = t * t * t * (10.f + t * (6.f * t - 15.f));
    return {r - on <= off - r ? 1.f - y : y, 30.f * t * t * (1.f - t) * (1.f - t) / w};
}
GPU VF cutoff(float r, float mid, float w) {
    w = fmaxf(w, 1.e-5f);
    if (r <= mid - w)
        return {1, 0};
    if (r >= mid + w)
        return {0, 0};
    float a = 1.57079632679f * (r - mid) / w;
    return {.5f - .5f * sinf(a), -0.78539816339f * cosf(a) / w};
}
GPU VF bond_order(float z, float beta, float n) {
    float x = beta * z;
    if (x <= 0.f)
        return {1.f, n == 1.f ? -.5f * beta : 0.f};
    float p = powf(x <= 1.f ? x : 1.f / x, n);
    float b = (x <= 1.f ? 1.f : rsqrtf(x)) * powf(1.f + p, -.5f / n);
    float ratio = (x <= 1.f ? p : 1.f) / (1.f + p);
    return {b, -.5f * b * ratio / z};
}
GPU VF tersoff(float r, float zi, float zj, bool cons, F a, F b) {
    VF weight = cutoff(r, b.z, b.w);
    if (!weight.e && !weight.f)
        return {0, 0};
    float bo;
    if (cons)
        bo = .5f * (bond_order(zi, b.x, b.y).e + bond_order(zj, b.x, b.y).e);
    else {
        float n = fmaxf(b.y, 1.e-3f), x = fmaxf(b.x, 0.f) * fmaxf(zi, 0.f);
        float p = x > 1.e-12f ? expf(clip(n * logf(x), -60.f, 60.f)) : 0.f;
        bo = powf(1.f + p, -.5f / n);
    }
    float rep = a.x * expf(clip(-a.z * r, -60.f, 30.f));
    float att = -bo * a.y * expf(clip(-a.w * r, -60.f, 30.f));
    return {weight.e * (rep + att), weight.e * (a.z * rep + a.w * att) - weight.f * (rep + att)};
}
GPU VF buckingham(float r, F a) {
    float d = fmaxf(r, a.w);
    float expv = a.x * expf(clip(-a.y * d, -60.f, 30.f));
    float z = d * d, v = a.z / fmaxf(z * z * z, 1.e-18f);
    VF val = {expv - v, a.y * expv - 6.f * v / d};
    if (r >= a.w)
        return val;
    float f = fmaxf(val.f, 10.f), w = a.w - r;
    return {val.e + f * w + 250.f * w * w, f + 500.f * w};
}
GPU VF sw_pair(float r, F a, F b) {
    float sig = fmaxf(a.y, 1.e-4f), d = r - a.z * sig;
    if (d >= -.001f)
        return {0, 0};
    float s = fmaxf(fmaxf(r, 1.e-4f) / sig, 1.e-4f);
    float p = b.x * expf(clip(-b.y * logf(s), -60.f, 60.f)), v = expf(clip(-b.z * logf(s), -60.f, 60.f));
    float t = a.x * a.w * expf(clip(sig / d, -60.f, 0.f));
    return {t * (p - v), t * ((b.y * p - b.z * v) / (sig * s) + (p - v) * sig / (d * d))};
}
GPU VF screened(float r, float alpha) {
    float inv = 1.f / r;
    if (alpha <= 0.f)
        return {inv, inv * inv};
    float x = alpha * r, g = expf(-x * x), t = 1.f / (1.f + .3275911f * x);
    float scaled =
        t * (.2548296f + t * (-.28449672f + t * (1.4214138f + t * (-1.4531521f + t * 1.0614054f))));
    float p = scaled * g * inv;
    return {p, (p + 1.1283792f * alpha * g) * inv};
}
GPU VF electro(float r, F a) {
    if (r >= a.z)
        return {0, 0};
    VF v = screened(r, a.y);
    if (a.w > 0.f) {
        v.e += a.w * (r - a.z) - screened(a.z, a.y).e;
        v.f -= a.w;
    } else if (a.y <= 0.f) {
        v.e -= .5f * a.w * r * r + (1.f / a.z - .5f * a.w * a.z * a.z);
        v.f += a.w * r;
    }
    return {a.x * v.e, a.x * v.f};
}
GPU void plus(VF &sum, VF v, float cap, U32 use = 0, VF profile = {1, 0}) {
    if (use) {
        v.f = v.f * profile.e + v.e * profile.f;
        v.e *= profile.e;
    }
    sum.e += v.e;
    sum.f += clip(v.f, -cap, cap);
}
GPU VF radial(const Pair &p, float r, float zi, float zj, float response, float cap) {
    U32 flags = p.meta.x, mask = p.meta.w;
    VF scale = {1, 0}, sum = {0, 0};
    if (mask) {
        if (r >= p.swa.w)
            flags &= ~mask;
        else
            scale = taper(r, p.swa.z, p.swa.w);
    }
    float safe = fmaxf(r, 1.e-4f);
    if (flags & PAIR_LENNARD_JONES) {
        float rc = p.harm.z;
        VF edge = rc > 0.f ? lj(rc, p.lj.x, p.lj.y) : VF{0, 0};
        plus(sum, lj_sf(r, p.lj.x, p.lj.y, rc, edge), cap, mask & PAIR_LENNARD_JONES, scale);
    }
    if (flags & PAIR_MORSE) {
        float t = expf(clip(-p.morse.y * (r - p.morse.z), -60.f, 30.f)), v = 1.f - t;
        plus(sum, {p.morse.x * (v * v - 1.f), -2.f * p.morse.y * p.morse.x * t * v}, cap,
             mask & PAIR_MORSE, scale);
    }
    if (flags & PAIR_TERSOFF_SIMPLE)
        plus(sum, tersoff(r, zi, zj, flags & PAIR_COORDINATION, p.ta, p.tb), cap);
    if ((flags & PAIR_YUKAWA) && (p.yuk.z <= 0 || r < p.yuk.z)) {
        float k = fmaxf(0.f, p.yuk.y), e = p.yuk.x * expf(clip(-k * safe, -60.f, 0.f)) / safe;
        plus(sum, {e - p.harm.w, e * (1.f / safe + k)}, cap, mask & PAIR_YUKAWA, scale);
    }
    if (flags & PAIR_WCA)
        plus(sum, wca(r, p.lj.z, p.lj.w), cap);
    if (flags & PAIR_BUCKINGHAM)
        plus(sum, buckingham(safe, p.buck), cap, mask & PAIR_BUCKINGHAM, scale);
    if ((flags & PAIR_HARMONIC) && (p.harm.y <= 0 || r < p.harm.y)) {
        float d = r - p.harm.x;
        plus(sum, {.5f * p.yuk.w * d * d, -p.yuk.w * d}, cap, mask & PAIR_HARMONIC, scale);
    }
    if (flags & PAIR_MIE) {
        float l = logf(clip(p.mie.x / safe, 1.e-6f, 20.f));
        float a = expf(clip(p.mie.z * l, -60.f, 60.f)), b = expf(clip(p.mie.w * l, -60.f, 60.f));
        float fac = p.gauss.w * p.mie.y;
        plus(sum, {fac * (a - b), fac * (p.mie.z * a - p.mie.w * b) / safe}, cap, mask & PAIR_MIE,
             scale);
    }
    if (flags & PAIR_GAUSSIAN) {
        float z = fmaxf(p.gauss.y * p.gauss.y, 1.e-8f), d = r - p.gauss.z;
        float e = p.gauss.x * expf(clip(-.5f * d * d / z, -60.f, 0.f));
        plus(sum, {e, e * d / z}, cap, mask & PAIR_GAUSSIAN, scale);
    }
    if (flags & PAIR_STILLINGER_WEBER)
        plus(sum, sw_pair(r, p.sw2, p.sw3), cap);
    if (flags & PAIR_COULOMB)
        plus(sum, electro(safe, p.coul), cap);
    if (flags & PAIR_COORDINATION)
        plus(sum, {0.f, -response * cutoff(r, p.bond.z, p.bond.w).f}, cap);
    if (flags & PAIR_SUTTON_CHEN) {
        F sc = pair_sutton_chen_params(p);
        float x = fminf(sc.y / safe, 20.f);
        float v = sc.x * powf(x, sc.z), pull = response * powf(x, sc.w);
        float force = (sc.z * v + sc.w * pull) / safe;
        plus(sum, {v * scale.e, force * scale.e + (v + pull) * scale.f}, cap);
    }
    return sum;
}
