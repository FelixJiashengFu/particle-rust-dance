"""Reduce the bundled RTX 2080 trials, validating every completed frame first."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from run_suite import ENGINES, Job, plan, read, sha, verify


def write(path, items):
    if not items:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def pctile(a, p):
    return float(np.quantile(a, p, method="inverted_cdf"))


def board_energy(samples, trial):
    """Approximate whole-board joules per 1000 steps. No baseline subtraction."""
    start, end = trial["timed_start_unix_us"], trial["timed_end_unix_us"]
    t = np.array([s["us"] for s in samples], dtype=np.int64)
    assert np.all(np.diff(t) > 0)
    watts = [s["power_w"] for s in samples]
    times = np.r_[start, t[(t > start) & (t < end)], end]
    power = np.interp(times, t, watts)
    return float(np.trapezoid(power, (times - start) * 1e-6) * 1000 / trial["steps"])


def collect(root, suite):
    folder = root / suite
    schedule = read(folder / "plan.json")
    assert schedule["card"] == "NVIDIA GeForce RTX 2080"
    jobs = [Job(**row) for row in schedule["jobs"]]
    if suite != "reference":
        assert jobs == plan(suite)
    else:
        assert jobs == [Job("reference", 20, 4, 1, "ommref")]
    assert len(jobs) == len(set(jobs))
    assert sorted(x.name for x in folder.glob("*.measurement.json")) == sorted(
        j.name + ".measurement.json" for j in jobs
    )
    items = []
    for index, job in enumerate(jobs):
        p = folder / (job.name + ".json")
        d = read(p)
        verify(job, d)
        measurement = read(folder / (job.name + ".measurement.json"))
        assert Job(**measurement["job"]) == job and sha(p) == measurement["json_sha256"]
        e0 = d["initial"]["energy"]
        frames = d["batches"]
        errors = [100 * (b["energy"] - e0) / abs(e0) for b in frames]
        timings = [b["elapsed_ms"] for b in frames]
        n = d["count"]
        tail = frames[len(frames) // 5 :]
        item = dict(
            suite=suite,
            seq=index + 1,
            n=n,
            batch=job.batch,
            mode=job.mode,
            repeat=job.trial,
            seed=job.seed,
            warm=job.warm,
            steps=job.steps,
            frames=len(frames),
            steps_s=d["steps_per_second"],
            elapsed_ms=d["elapsed_ms"],
            frame_p50=median(timings),
            frame_p95=pctile(timings, 0.95),
            frame_max=max(timings),
            late_pct=100 * sum(t > 1000 / 60 for t in timings) / len(timings),
            device_ms=d["device_ms"],
            activate_ms=d["activation_ms"],
            wall_ms=measurement["wall_ms"],
            sum_submit_ms=sum(q["submit_ms"] for q in frames),
            initial_energy=e0,
            final_energy=d["final"]["energy"],
            peak_drift_pct=max(map(abs, errors)),
            signed_final_pct=100 * (d["final"]["energy"] - e0) / abs(e0),
            tail_ke_per_atom=sum(b["kinetic"] for b in tail) / n / len(tail),
            before_temp=measurement["before"]["temp_c"],
            after_temp=measurement["after"]["temp_c"],
            initial_sha256=d["initial"]["phase_sha256"],
            before_w=measurement["before"]["power_w"],
            after_w=measurement["after"]["power_w"],
            final_sha256=d["final"]["phase_sha256"],
            provider=d["provider"],
            adapter=d["adapter"],
            backend=d.get("adapter_backend", ""),
            graph_steps=d.get("cuda_dispatch", {}).get("graph_steps", ""),
            team=d.get("cuda_dispatch", {}).get("threads_per_particle", ""),
            binary_sha256=schedule["binary_sha256"],
            trial=job.name,
        )
        if suite == "memory":
            samples = measurement["telemetry"]
            active = [r for r in samples if d["timed_start_unix_us"] <= r["us"] <= d["timed_end_unix_us"]]
            assert len(active) >= 2, (job, len(active))
            item.update(
                active_samples=len(active),
                board_j_per_1000=board_energy(samples, d),
                vram_start=measurement["before"]["used_mib"],
                vram_peak=max(q["used_mib"] for q in samples),
                vram_delta=max(q["used_mib"] for q in samples) - measurement["before"]["used_mib"],
                active_w=median(q["power_w"] for q in active),
                active_gpu_pct=median(q["gpu_pct"] for q in active),
                active_clock=median(q["graphics_mhz"] for q in active),
                peak_temp=max(q["temp_c"] for q in samples),
            )
        items.append(item)
    return items


def arrays(d):
    rows = d["particles"]
    return tuple(np.array([x[field] for x in rows], dtype="f4").astype("f8") for field in ["xyz", "velocity"])


def independent(pos, vel, box, hist=False):
    """Float64, unique minimum-image pairs, independent of all four solvers."""
    rc = 2.5
    c = rc**-6
    u0 = 4 * c * (c - 1)
    fc = 24 * c * (2 * c - 1) / rc
    n = len(pos)
    pot = 0.0
    contacts = 0
    edges = np.linspace(0.75, 2.5, 71)
    counts = np.zeros(len(edges) - 1)
    ids = np.arange(n)[None, :]
    for i in range(0, n, 80):
        d = pos[i : i + 80, None, :] - pos[None, :, :]
        d -= box * np.rint(d / box)
        d2 = np.einsum("ijk,ijk->ij", d, d)
        r = np.sqrt(d2[(ids > ids[:, i : i + 80].T) & (d2 < rc * rc)])
        assert (r > 0).all()
        a = r**-6
        pot += np.sum(4 * a * (a - 1) - u0 + (r - rc) * fc)
        if hist:
            contacts += int(np.count_nonzero(r < 1.5))
            counts += np.histogram(r, bins=edges)[0]
    kin = float(0.5 * np.sum(vel * vel))
    if not hist:
        return float(pot) + kin
    norm = n * (n - 1) * 0.5 / box**3 * (4 * np.pi / 3) * (edges[1:] ** 3 - edges[:-1] ** 3)
    return float(pot) + kin, 2 * contacts / n, (edges[1:] + edges[:-1]) / 2, counts / norm


def rms(d):
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def trial(root, r):
    return read(root / r["suite"] / (r["trial"] + ".json"))


def snapshots(root, items):
    ref = {r["n"]: r for r in items if r["mode"] == "ommref" and r["repeat"] == 1}
    base = {
        r["n"]: r
        for r in items
        if r["suite"] == "main" and r["mode"] == "wgpu" and r["repeat"] == 1 and r["batch"] == 4
    }
    accuracy = []
    for n in sorted(ref):
        if n not in base:
            continue
        dref = trial(root, ref[n])
        source = trial(root, base[n])
        x0, v0 = arrays(source["initial"])
        L = float(np.float32(source["box_edge"]))
        initial = independent(x0, v0, L)
        ref_x, ref_v = arrays(dref["final"])
        for row in items:
            if (
                row["n"] != n
                or row["batch"] != 4
                or row["repeat"] != 1
                or row["suite"] not in ("main", "control", "reference")
            ):
                continue
            d = trial(root, row)
            x_init, v_init = arrays(d["initial"])
            assert np.array_equal(x0, x_init) and np.array_equal(v0, v_init)
            x, v = arrays(d["final"])
            final = independent(x, v, L)
            accuracy.append(
                dict(
                    n=n,
                    mode=row["mode"],
                    rms_pos=rms(x - ref_x),
                    rms_vel=rms(v - ref_v),
                    max_displacement=float(np.linalg.norm(x - ref_x, axis=1).max()),
                    e0_64=initial,
                    ef_64=final,
                    ef_display=d["final"]["energy"],
                    delta_per_atom=abs(final - d["final"]["energy"]) / n,
                    signed_drift_64_pct=100 * (final - initial) / abs(initial),
                )
            )
    return accuracy


def structures(root, items):
    data = []
    curves = []
    for r in items:
        if r["suite"] != "long":
            continue
        d = trial(root, r)
        x, v = arrays(d["final"])
        energy, z, mid, g = independent(x, v, float(np.float32(d["box_edge"])), True)
        row = {
            k: r[k]
            for k in ["n", "mode", "seed", "steps", "peak_drift_pct", "signed_final_pct", "tail_ke_per_atom"]
        }
        data.append(
            dict(
                **row, neighbors=z, endpoint_u_abs_error_per_atom=abs(energy - d["final"]["energy"]) / r["n"]
            )
        )
        for center, value in zip(mid, g, strict=True):
            curves.append(dict(n=r["n"], mode=r["mode"], seed=r["seed"], r=center, g=value))
    return data, curves


def summary(items):
    groups = defaultdict(list)
    for r in items:
        groups[(r["suite"], r["n"], r["batch"], r["mode"])].append(r)
    cols = "steps_s elapsed_ms frame_p50 frame_p95 frame_max late_pct device_ms activate_ms wall_ms sum_submit_ms peak_drift_pct signed_final_pct tail_ke_per_atom before_temp after_temp".split()
    output = []
    resources = []
    for (suite, n, b, e), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["repeat"])
        rate = [r["steps_s"] for r in rows]
        key = dict(suite=suite, n=n, batch=b, mode=e)
        med = {k: median(x[k] for x in rows) for k in cols}
        vals = dict(
            **key,
            runs=len(rows),
            **med,
            minimum=min(rate),
            maximum=max(rate),
            q1=np.quantile(rate, 0.25),
            q3=np.quantile(rate, 0.75),
            distinct_phases=len({r["final_sha256"] for r in rows}),
            max_drift=max(x["peak_drift_pct"] for x in rows),
        )
        output.append(vals)
        if suite == "memory":
            ext = "active_samples vram_start vram_delta vram_peak active_w active_gpu_pct active_clock peak_temp".split()
            resources.append(dict(**key, **{k: median(r[k] for r in rows) for k in ext}))
    return output, resources


def contrasts(items):
    # Re-sample whole counterbalanced rounds, preserving engine pairs.
    rng = np.random.default_rng(208042)
    joined = defaultdict(dict)
    for r in items:
        if r["suite"] == "main":
            joined[r["n"], r["batch"], r["mode"]][r["repeat"]] = r["steps_s"]
    out = []
    for n, b in sorted({k[:2] for k in joined}):
        for left in ["cuda", "openmm", "lammps"]:
            for right in ["wgpu", "cuda"]:
                if left == right:
                    continue
                a = np.array([joined[n, b, left][i] for i in range(1, 9)])
                z = np.array([joined[n, b, right][i] for i in range(1, 9)])
                take = rng.integers(0, len(a), size=(20000, len(a)))
                boot = np.median(a[take], axis=1) / np.median(z[take], axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                out.append(
                    dict(
                        n=n,
                        batch=b,
                        numerator=left,
                        denominator=right,
                        ratio=np.median(a) / np.median(z),
                        lo=lo,
                        hi=hi,
                        wins=int((a > z).sum()),
                    )
                )
    return out


def sensitivity(items):
    """Post-hoc diagnostic. All primary metrics above retain every measured trial."""
    outputs = []
    grouped = defaultdict(list)
    for r in items:
        if r["suite"] == "main":
            grouped[r["n"], r["batch"]].append(r)
    for (n, batch), group in sorted(grouped.items()):
        flagged = [r for r in group if r["before_w"] > 100]
        omit = {r["repeat"] for r in flagged}
        assert len(group) == 32
        for mode in ENGINES:
            rates = {r["repeat"]: r["steps_s"] for r in group if r["mode"] == mode}
            full = median(rates.values())
            subset = [v for i, v in rates.items() if i not in omit]
            kept = median(subset) if subset else None
            outputs.append(
                dict(
                    n=n,
                    batch=batch,
                    mode=mode,
                    full_median=full,
                    flagged=len(flagged),
                    omitted_rounds=" ".join(map(str, sorted(omit))),
                    retained=len(subset),
                    subset_median=kept,
                    change_pct=100 * (kept / full - 1) if kept else None,
                )
            )
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suites", nargs="+", default=["main", "control", "reference", "memory", "long"])
    p.add_argument("--fast", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Please enable normal Python assertions for validation.")
    items = []
    for suite in a.suites:
        rows = collect(a.raw, suite)
        print(suite, len(rows), flush=True)
        items += rows
    starts = {}
    for r in items:
        key = r["n"], r["seed"]
        assert r["initial_sha256"] == starts.setdefault(key, r["initial_sha256"])
    assert len({r["binary_sha256"] for r in items if r["suite"] != "pilot"}) <= 1
    a.out.mkdir(parents=True, exist_ok=False)
    out, mem = summary(items)
    write(a.out / "summary.csv", out)
    write(a.out / "resources.csv", mem)
    write(a.out / "sensitivity.csv", sensitivity(items))
    fields = "seq n batch mode repeat before_w after_w active_samples vram_start vram_peak vram_delta active_w active_gpu_pct active_clock peak_temp board_j_per_1000".split()
    write(a.out / "resource-runs.csv", [{k: r[k] for k in fields} for r in items if r["suite"] == "memory"])
    write(a.out / "comparisons.csv", contrasts(items))
    common = set.intersection(*(set(r) for r in items))
    write(a.out / "runs.csv", [{k: v for k, v in r.items() if k in common} for r in items])
    print(
        "Checked",
        len(items),
        "trials;",
        len(out),
        "conditions;",
        sum(r["steps"] for r in items),
        "timed steps.",
        flush=True,
    )
    if not a.fast:
        write(a.out / "accuracy.csv", snapshots(a.raw, items))
        long, rdf = structures(a.raw, items)
        write(a.out / "long.csv", long)
        write(a.out / "rdf.csv", rdf)
    print("Complete.", flush=True)


if __name__ == "__main__":
    main()
