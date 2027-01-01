// Deterministic cell list, with no assumption about occupancy. Only the scratch
// order is permuted. The persistent particle index remains stable on the device.
KERNEL(clear_cells) {
    U32 i = tid();
    if (i < q->steps[slot].grid.w)
        q->heads[i] = -1;
    if (!i)
        q->total[0] = 0;
}
KERNEL(drift_and_bin) {
    U32 i = tid();
    const Uniform &u = q->steps[slot];
    if (i >= u.count.x)
        return;
    Particle p = q->p[i];
    if (!option) {
        move(q, p, i, u);
        q->p[i] = p;
    }
    int3 c = cell_of(xyz(p.pos), u);
    U32 key = linear_cell(c.x, c.y, c.z, u);
    q->next[i] = atomicExch(&q->heads[key], int(i));
}
GPU bool less_id(System *q, U32 i, U32 j) {
    U32 a = q->p[i].meta.y, b = q->p[j].meta.y;
    return a != b ? a < b : i < j;
}
GPU void sink(System *q, U32 *a, U32 count, U32 root) {
    U32 item = a[root];
    for (U32 next = root * 2 + 1; next < count; next = root * 2 + 1) {
        if (next + 1 < count && less_id(q, a[next], a[next + 1]))
            next++;
        if (!less_id(q, item, a[next]))
            break;
        a[root] = a[next];
        root = next;
    }
    a[root] = item;
}
KERNEL(pack_cells) {
    U32 cell = tid();
    if (cell >= q->steps[slot].grid.w)
        return;
    int head = q->heads[cell];
    if (head < 0) {
        q->ranges[cell] = make_uint2(0, 0);
        return;
    }
    U32 size = 0;
    for (int i = head; i >= 0; i = q->next[i])
        size++;
    U32 base = atomicAdd(q->total, size);
    q->ranges[cell] = make_uint2(base, base + size);
    U32 *order = q->order + base;
    U32 n = 0;
    if (size <= 48) {
        for (int i = head; i >= 0; i = q->next[i]) {
            U32 j = n++;
            while (j && less_id(q, U32(i), order[j - 1])) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = i;
        }
    } else {
        // Large cells avoid the quadratic insertion sort.
        for (int i = head; i >= 0; i = q->next[i])
            order[n++] = U32(i);
        for (U32 k = size / 2; k > 0; k--)
            sink(q, order, size, k - 1);
        for (U32 k = size; k > 1; k--) {
            U32 t = order[0];
            order[0] = order[k - 1];
            order[k - 1] = t;
            sink(q, order, k - 1, 0);
        }
    }
}
