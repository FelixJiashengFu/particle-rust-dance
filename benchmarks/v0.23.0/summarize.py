"""Validate and reduce isolated engine-bench JSON reports. Uses NumPy for a separate energy calculation."""

import argparse
import csv
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

ORDER = ["native", "cpu", "cpu-sparse", "cpu-direct", "openmm", "lammps"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def csv_out(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantify(arr, p):
    return sorted(arr)[max(0, math.ceil(p * len(arr)) - 1)]


def coords(point, count):
    atoms = point["particles"]
    assert len(atoms) == count and all(a["id"] == i for i, a in enumerate(atoms))
    buf = b"".join(struct.pack("<I6f", a["id"], *a["xyz"], *a["velocity"]) for a in atoms)
    assert hashlib.sha256(buf).hexdigest() == point["phase_sha256"]
    xyz = np.array([a["xyz"] for a in atoms], dtype="<f4").astype(float)
    vel = np.array([a["velocity"] for a in atoms], dtype="<f4").astype(float)
    assert np.isfinite(xyz).all() and np.isfinite(vel).all()
    return xyz, vel


def energy(pos, vel, box):
    # Independent all-pairs potential from unwrapped endpoint coordinates.
    # The fixed example uses m=epsilon=sigma=1 and a force shift at r_c=2.5.
    cut = 2.5
    u_c = (1.0 / cut) ** 6
    shift = 4 * u_c * (u_c - 1)
    force = 24 * u_c * (2 * u_c - 1) / cut
    pe = 0.0
    ids = np.arange(len(pos))
    for i in range(0, len(pos), 80):
        d = pos[i : i + 80, None, :] - pos[None, :, :]
        d -= box * np.rint(d / box)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        r = np.sqrt(r2[(r2 < cut * cut) & (ids[None, :] > ids[i : i + 80, None])])
        assert (r > 0).all()
        u = (1 / r) ** 6
        pe += np.sum(4 * u * (u - 1) - shift + (r - cut) * force)
    return float(pe + 0.5 * np.sum(vel * vel))


def point_rms(x, y):
    return float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))


def collect(root, name, expect_repeats):
    records = []
    points = {}
    first = {}
    reports = {}
    phase = defaultdict(set)
    for path in sorted((root / name).glob("*_*.json")):
        if path.name.endswith(".mem.json"):
            continue
        version, n, b, e, r = path.stem.split("_")
        n, b, r = map(int, (n, b, r))
        d = read(path)
        m = read(path.with_suffix(".mem.json"))
        batches = d["batches"]
        assert d["schema"] == "particle-dance.engine-bench.v1"
        assert d["engine"] == e and d["count"] == n == d["side"] ** 3 and d["batch"] == b
        assert d["seed"] == 42 and d["threads"] == 8
        assert d["version"] == {"current": "0.23.0", "before": "0.22.1"}[version]
        assert (d["warmup"], d["steps"]) == ((16, 256) if name == "batch" else (20, 1000))
        if name == "comparison":
            assert b == 4 and n in (216, 1000, 4096)
        elif name == "long":
            assert b == 250 and n in (216, 1000, 4096) and version == "current"
        else:
            assert b in (1, 4, 16, 64) and n == 1000 and version == "current"
        assert np.float32(d["box_edge"]) == np.float32(float(np.float32(7.6)) * d["side"] / 6)
        assert np.float32(d["dt"]) == np.float32(0.002)
        assert d["initial"]["step"] == 0 and m["peak_rss"] > 0
        elapsed = [q["elapsed_ms"] for q in batches]
        assert all(0 <= q["submit_ms"] <= q["elapsed_ms"] for q in batches)
        assert len(batches) == (d["steps"] + b - 1) // b
        step = d["warmup"]
        for q in batches:
            assert 0 < q["steps"] <= b
            step += q["steps"]
            assert step == q["step"]
        assert step == d["final"]["step"] == d["warmup"] + d["steps"]
        assert math.isclose(d["elapsed_ms"], sum(elapsed), rel_tol=1e-10)
        assert math.isclose(d["steps_per_second"], d["steps"] * 1e3 / sum(elapsed), rel_tol=1e-10)
        h = d["initial"]["phase_sha256"]
        assert h == first.setdefault(n, h), (h, first, n)
        phase[(version, n, b, e)].add(d["final"]["phase_sha256"])
        et0 = d["initial"]["energy"]
        peak = max(abs(row["energy"] - et0) for row in batches)
        records.append(
            dict(
                suite=name,
                build=version,
                version=d["version"],
                engine=e,
                n=n,
                batch=b,
                repeat=r,
                steps=d["steps"],
                warmup=d["warmup"],
                frames=len(batches),
                seed=d["seed"],
                elapsed_ms=d["elapsed_ms"],
                steps_s=d["steps_per_second"],
                frame_p50_ms=median(elapsed),
                frame_p95_ms=quantify(elapsed, 0.95),
                frame_ms_max=max(elapsed),
                device_ms=d["device_ms"],
                activation_ms=d["activation_ms"],
                peak_rss_mib=m["peak_rss"] / 2**20,
                worker_rss_mib=m["peak_worker_rss"] / 2**20,
                host_rss_mib=m["peak_host_rss"] / 2**20,
                rss_samples=m["samples"],
                process_wall_ms=m["wall_ms"],
                initial_energy=et0,
                endpoint_energy=d["final"]["energy"],
                max_energy_drift_pct=100 * peak / abs(et0),
                initial_sha256=h,
                endpoint_sha256=d["final"]["phase_sha256"],
            )
        )
        if r == 1 and name == "comparison":
            i = coords(d["initial"], n)
            f = coords(d["final"], n)
            points[(version, n, e)] = (i, f)
            reports[(version, n, e)] = d
    cases = defaultdict(list)
    for rec in records:
        cases[(rec["build"], rec["n"], rec["batch"], rec["engine"])].append(rec)
    assert len(cases) == {"comparison": 36, "long": 18, "batch": 24}[name], len(cases)
    summary = []
    for k, observations in cases.items():
        version, n, b, e = k
        assert sorted(x["repeat"] for x in observations) == list(range(1, expect_repeats + 1))
        assert e in ORDER
        assert phase[(version, n, b, "cpu")] == phase[(version, n, b, "cpu-sparse")], k
        cols = "elapsed_ms steps_s frame_p50_ms frame_p95_ms frame_ms_max device_ms activation_ms peak_rss_mib host_rss_mib worker_rss_mib max_energy_drift_pct".split()
        rates = sorted(x["steps_s"] for x in observations)
        result = dict(
            suite=name,
            build=version,
            n=n,
            batch=b,
            engine=e,
            **{col: median(x[col] for x in observations) for col in cols},
            min_rate=min(rates),
            max_rate=max(rates),
            q25_rate=float(np.quantile(rates, 0.25)),
            q75_rate=float(np.quantile(rates, 0.75)),
            endpoint_variants=len(phase[k]),
            worst_drift=max(x["max_energy_drift_pct"] for x in observations),
        )
        summary.append(result)
        assert all(math.isfinite(x) for x in result.values() if isinstance(x, float))
    accuracy = endpoint_metrics(points, reports) if name == "comparison" else []
    return records, summary, accuracy


def endpoint_metrics(points, reports):
    accuracy = []
    for n in (216, 1000, 4096):
        orig = points["current", n, "native"][0]
        box = float(np.float32(reports["current", n, "native"]["box_edge"]))
        initial_energy = energy(*orig, box)
        ref = points["current", n, "openmm"][1]
        for e in ORDER:
            ini, end = points["current", n, e]
            old = points["before", n, e][1]
            assert all(np.array_equal(a, b) for a, b in zip(ini, orig))
            replay = energy(*end, box)
            d = reports["current", n, e]
            accuracy.append(
                dict(
                    n=n,
                    engine=e,
                    openmm_rmsd=point_rms(end[0], ref[0]),
                    openmm_velocity_rms=point_rms(end[1], ref[1]),
                    rmsd_vs_before=point_rms(end[0], old[0]),
                    rmsvel_vs_before=point_rms(end[1], old[1]),
                    initial_E64=initial_energy,
                    final_E64=replay,
                    final_E_display=d["final"]["energy"],
                    final_E_abs_per_particle=abs(replay - d["final"]["energy"]) / n,
                    e64_drift_pct=100 * abs(replay - initial_energy) / abs(initial_energy),
                )
            )
    return accuracy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    runs = []
    summary = []
    accuracy = []
    for suite in ["comparison", "long", "batch"]:
        data, rows, xyz = collect(args.root, suite, args.repeats)
        runs.extend(data)
        summary.extend(rows)
        accuracy.extend(xyz)
    for n in (216, 1000, 4096):
        assert len({r["initial_sha256"] for r in runs if r["n"] == n}) == 1
    args.out.mkdir(exist_ok=False, parents=True)
    csv_out(args.out / "runs.csv", runs)
    csv_out(args.out / "summary.csv", summary)
    csv_out(args.out / "accuracy.csv", accuracy)
    print("Checked", len(runs), "runs,", len(summary), "groups and", len(accuracy), "endpoint comparisons.")
    print(
        "Maximum number of distinct final states in a group", max(row["endpoint_variants"] for row in summary)
    )


if __name__ == "__main__":
    main()
