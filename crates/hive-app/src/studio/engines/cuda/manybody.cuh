// Coordination, embedding and explicit angular many-body terms.
KERNEL(coordination) {
    U32 i = tid();
    const Uniform &u = q->steps[slot];
    if (i >= u.count.x)
        return;
    V x = xyz(q->p[i].pos);
    U32 t = q->p[i].meta.x;
    float sum = 0;
    neighbors(q, u, x, 0, 1, [&](U32 j) {
        V d = delta(x, xyz(q->p[j].pos), u);
        float r2 = dot(d, d);
        if (r2 < 1.e-10f)
            return;
        float r = sqrtf(r2);
        if (option == 0) {
            sum += cutoff(r, u.wall.z, u.wall.w).e;
        } else {
            const Pair &p = q->pairs[t * u.count.y + q->p[j].meta.x];
            if (option == 1 && (p.meta.x & PAIR_TERSOFF_SIMPLE)) {
                float w = cutoff(r, p.tb.z, p.tb.w).e;
                float db = bond_order(q->aux[i].w, p.tb.x, p.tb.y).f;
                sum -= .5f * w * p.ta.y * expf(-p.ta.w * r) * db;
            }
            if (option == 2 && (p.meta.x & PAIR_SUTTON_CHEN) && r < p.swa.w) {
                F sc = pair_sutton_chen_params(p);
                float x = fminf(sc.y / fmaxf(r, 1.e-4f), 20.f);
                sum += powf(x, sc.w) * taper(r, p.swa.z, p.swa.w).e;
            }
        }
    });
    if (option == 0)
        q->aux[i].w = sum;
    else {
        if (option == 2)
            sum = sum > 0.f
                      ? -.5f * pair_sutton_chen_strength(q->pairs[t * (u.count.y + 1)]) * rsqrtf(sum)
                      : 0.f;
        q->p[i].meta.w = particle_encode_response_slope(sum);
    }
}
struct Arm {
    V dir;
    float r, weight, alpha;
    U32 type;
};
GPU bool make_arm(System *q, U32 apex, U32 i, const Uniform &u, Arm &arm) {
    if (apex == i)
        return false;
    arm.type = q->p[i].meta.x;
    const Pair &p = q->pairs[q->p[apex].meta.x * u.count.y + arm.type];
    if (!(p.meta.x & PAIR_STILLINGER_WEBER))
        return false;
    V d = delta(xyz(q->p[i].pos), xyz(q->p[apex].pos), u);
    float r2 = dot(d, d);
    if (r2 < 1.e-10f)
        return false;
    float r = sqrtf(r2), sig = fmaxf(p.sw2.y, 1.e-4f), denom = r - p.sw2.z * sig;
    if (denom >= -.001f)
        return false;
    arm.r = r;
    arm.dir = d / r;
    arm.weight = expf(clip(p.swa.x * sig / denom, -60.f, 0.f));
    arm.alpha = -p.swa.x * sig / (denom * denom);
    return true;
}
GPU void angle_term(System *q, const Uniform &u, U32 center, const Arm &a, const Arm &b, bool apex, V &f,
                    float &pe, float &vir) {
    U32 high = max(a.type, b.type), low = min(a.type, b.type);
    U32 k = q->p[center].meta.x * ((u.count.y * (u.count.y + 1)) / 2) + (high * (high + 1)) / 2 + low;
    F par = q->triplets[k];
    if (par.w == 0.f || par.y == 0.f)
        return;
    float c = clip(dot(a.dir, b.dir), -1.f, 1.f), d = c - par.z;
    float pref = par.x * par.y * a.weight * b.weight;
    float e = pref * d * d, t = 2.f * pref * d;
    V ga = a.dir * (e * a.alpha) + (b.dir - a.dir * c) * (t / a.r);
    pe += e / 3.f;
    if (apex) {
        V gb = b.dir * (e * b.alpha) + (a.dir - b.dir * c) * (t / b.r);
        f = f + (ga + gb);
        vir -= dot(a.dir, ga) * a.r + dot(b.dir, gb) * b.r;
    } else
        f = f - ga;
}
// Gather in a fixed order, including contributions as both central atom and arm.
// Each thread writes one atom. No atomic reductions or fixed-size bond lists.
KERNEL(angular) {
    U32 id = tid();
    const Uniform &u = q->steps[slot];
    if (id >= u.count.x)
        return;
    V x = xyz(q->p[id].pos), f = v3(0, 0, 0);
    float pe = 0.f, vir = 0.f;
    neighbors(q, u, x, 0, 1, [&](U32 j) {
        U32 aidx = j;
        Arm a, b;
        if (make_arm(q, id, aidx, u, a)) {
            neighbors(q, u, x, 0, 1, [&](U32 j) {
                if (j > aidx && make_arm(q, id, j, u, b))
                    angle_term(q, u, id, a, b, true, f, pe, vir);
            });
        }
        if (make_arm(q, aidx, id, u, a)) {
            V center = xyz(q->p[aidx].pos);
            neighbors(q, u, center, 0, 1, [&](U32 j) {
                if (j != id && make_arm(q, aidx, j, u, b))
                    angle_term(q, u, aidx, a, b, false, f, pe, vir);
            });
        }
    });
    q->extra[id] = v4(f, pe);
    q->virial[id] = vir;
}
