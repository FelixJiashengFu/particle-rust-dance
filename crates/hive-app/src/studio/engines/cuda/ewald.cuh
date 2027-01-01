// Reciprocal-space Ewald sum on the CUDA device. The wave vectors, screening
// and weights are shared with the CPU/wgpu plan, including the k=0 term.
struct Field {
    double x, y, z, e, w;
    GPU void accumulate(const Field &v) {
        x += v.x;
        y += v.y;
        z += v.z;
        e += v.e;
        w += v.w;
    }
};
GPU double phase(const Wave &k, F p) {
    return k.x * p.x + k.y * p.y + k.z * p.z;
}
KERNEL(fourier) {
    const Uniform &u = q->steps[slot];
    const Wave &k = q->waves[blockIdx.x];
    U32 lane = threadIdx.x;
    __shared__ double2 rho[128];
    double re = 0, im = 0;
    for (U32 i = lane; i < u.count.x; i += blockDim.x) {
        const Particle &p = q->p[i];
        double charge = q->species[p.meta.x].phys.w;
        double s, c;
        sincos(phase(k, p.pos), &s, &c);
        re += charge * c;
        im += charge * s;
    }
    rho[lane] = make_double2(re, im);
    __syncthreads();
    for (U32 stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) {
            rho[lane].x += rho[lane + stride].x;
            rho[lane].y += rho[lane + stride].y;
        }
        __syncthreads();
    }
    if (lane == 0)
        q->density[blockIdx.x] = rho[0];
}
KERNEL(field) {
    const Uniform &u = q->steps[slot];
    U32 i = blockIdx.x, lane = threadIdx.x;
    __shared__ Field parts[128];
    F pos = q->p[i].pos;
    double charge = q->species[q->p[i].meta.x].phys.w;
    Field a = {0, 0, 0, 0, 0};
    for (U32 t = lane; t < option; t += blockDim.x) {
        const Wave &w = q->waves[t];
        double2 rho = q->density[t];
        double s, c;
        sincos(phase(w, pos), &s, &c);
        double potential = charge * (rho.x * c + rho.y * s);
        double gradient = 2. * charge * w.energy * (rho.x * s - rho.y * c);
        a.x += w.x * gradient;
        a.y += w.y * gradient;
        a.z += w.z * gradient;
        a.e += w.energy * potential;
        a.w += w.virial * potential;
    }
    parts[lane] = a;
    __syncthreads();
    for (U32 stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride)
            parts[lane].accumulate(parts[lane + stride]);
        __syncthreads();
    }
    if (lane)
        return;
    Field t = parts[0];
    F extra = u.flags.y ? q->extra[i] : make_float4(0, 0, 0, 0);
    float vir = u.flags.y ? q->virial[i] : 0.f;
    q->extra[i] = make_float4(extra.x + float(t.x), extra.y + float(t.y), extra.z + float(t.z),
                              extra.w + float(t.e + charge * charge * q->waves[0].self_e));
    q->virial[i] = vir + float(t.w + charge * charge * q->waves[0].self_v);
}
