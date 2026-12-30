"""Launch the actual Particle/Dance PTX against independently evaluated LJ forces."""

import ctypes as c
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
raw = Path(os.getenv("PD_RAW", root / "raw"))
module = next(
    p
    for p in [
        root / "studio.ptx.gz",
        root / "../../crates/hive-app/src/studio/engines/cuda/studio.ptx.gz",
        root / "app/crates/hive-app/src/studio/engines/cuda/studio.ptx.gz",
    ]
    if p.is_file()
)
ptx = gzip.decompress(module.read_bytes())
assert hashlib.sha256(ptx).hexdigest() == "89fbd4208c82a2462c6912ed589f75e306201950f84041fbfa9eda196f8054b4"

driver = c.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else c.CDLL("libcuda.so.1")


def call(name, *args):
    rc = getattr(driver, "cu" + name)(*args)
    if rc:
        msg = c.c_char_p()
        driver.cuGetErrorString(rc, c.byref(msg))
        raise RuntimeError((name, rc, msg.value))


ptr = c.c_void_p
call("Init", 0)
ctx = ptr()
call("DevicePrimaryCtxRetain", c.byref(ctx), 0)
call("CtxPushCurrent_v2", ctx)
mod = ptr()
model = c.create_string_buffer(ptx)
call("ModuleLoadData", c.byref(mod), model)
name = c.create_string_buffer(180)
call("DeviceGetName", name, 180, 0)
gpu = name.value.decode()
print("CUDA device", gpu, flush=True)
assert "RTX 2080" in gpu
functions = {}


def kernel(name, num, block=128, flags=0):
    if name not in functions:
        k = ptr()
        call("ModuleGetFunction", c.byref(k), mod, c.c_char_p(name.encode()))
        functions[name] = k
    k = functions[name]
    vals = [c.c_uint64(state), c.c_uint(0), c.c_uint(flags)]
    args = (ptr * len(vals))(*(c.addressof(v) for v in vals))
    call("LaunchKernel", k, (num + block - 1) // block, 1, 1, block, 1, 1, 0, ptr(), args, ptr())


def write(addr, array):
    assert array.flags.c_contiguous
    call("MemcpyHtoD_v2", c.c_uint64(addr), ptr(array.ctypes.data), c.c_size_t(array.nbytes))


def read(addr, array):
    assert array.flags.c_contiguous
    call("MemcpyDtoH_v2", ptr(array.ctypes.data), c.c_uint64(addr), c.c_size_t(array.nbytes))


def put(arr):
    addr = c.c_uint64()
    size = arr if isinstance(arr, int) else arr.nbytes
    call("MemAlloc_v2", c.byref(addr), c.c_size_t(size))
    if not isinstance(arr, int):
        write(addr.value, arr)
    return addr.value


def exact(x, L):
    d = x[:, None, :] - x[None, :, :]
    d -= L * np.rint(d / L)
    r2 = (d * d).sum(2)
    mask = (r2 > 1e-10) & (r2 < 6.25)
    r = np.sqrt(np.where(mask, r2, 1.0))
    u = r**-6
    uc = 2.5**-6
    fc = 24 * uc * (2 * uc - 1) / 2.5
    E = np.where(mask, 4 * (u * (u - 1) - uc * (uc - 1)) + (r - 2.5) * fc, 0.0)
    F = np.where(mask, (24 * u * (2 * u - 1) / r - fc) / r, 0.0)
    return ((d * F[:, :, None]).sum(1), 0.5 * E.sum(1))


def step(first=False, team=8):
    kernel("clear_cells", cells)
    kernel("drift_and_bin", n, 128, int(first))
    kernel("pack_cells", cells, 64)
    kernel("fluid_" + str(team), n * team, 128, int(first))
    kernel("totals", 256, 256)


def probe(n0):
    global n, cells, state
    n = n0
    case = json.loads((raw / "main" / f"main-{n:04}-b0004-s42-r01-wgpu.json").read_text())
    rows = case["initial"]["particles"]
    pos = np.array([p["xyz"] for p in rows], dtype="f4")
    vel = np.array([p["velocity"] for p in rows], dtype="f4")
    side = float(np.float32(case["box_edge"]))
    g = int(np.floor(side / 2.5))
    cells = g**3
    part = np.zeros((n, 16), dtype="<f4")
    part[:, :3] = pos
    part[:, 4:7] = vel
    part[:, 7] = 1.0
    part.view("u4")[:, 13] = np.arange(n)
    aux = np.zeros((n, 4), dtype="<f4")
    aux[:, :3] = pos
    pair = np.zeros(64, dtype="<f4")
    pair.view("u4")[0] = 1
    pair[4:6] = 1
    pair[11] = 6.25
    pair[26] = 2.5
    uniforms = np.zeros((11, 4), dtype="<f4")
    uniforms.view("u4")[0] = [g, g, g, cells]
    uniforms.view("u4")[1] = [n, 1, 1, 0]
    uniforms[4] = [side, side, side, 2.5]
    uniforms[5] = [0.002, 100, 100000, 0]
    counters = np.zeros(2, dtype="u4")
    stats = np.zeros(16, dtype="f4")
    slots = [
        put(v)
        for v in [
            part,
            aux,
            pair,
            144,
            16,
            cells * 4,
            n * 4,
            n * 4,
            cells * 8,
            counters,
            n * 4,
            stats,
            uniforms,
            16,
        ]
    ]
    state = put(np.asarray(slots + [0, 0], dtype="<u8"))
    orig = part.copy()
    data = []
    for team in [1, 4, 8, 16]:
        write(slots[0], orig)
        write(slots[1], aux)
        step(True, team)
        read(slots[0], part)
        assert np.array_equal(part[:, :8], orig[:, :8])
        for _ in range(19):
            step(False, team)
        read(slots[0], part)
        read(slots[9], counters)
        read(slots[11], stats)
        assert tuple(counters) == (n, 0), counters
        f, u = exact(part[:, :3].astype(float), side)
        err = np.abs(part[:, 8:11] - f)
        ep = np.abs(part[:, 11] - u)
        assert np.isfinite(part).all() and err.max() < 0.001 and ep.max() < 0.0001, (err.max(), ep.max())
        rec = dict(
            n=n,
            team=team,
            step=19,
            max_axis=float(err.max()),
            rms_component=float(np.sqrt((err**2).mean())),
            max_U=float(ep.max()),
            energy=float(stats[1] + stats[2]),
        )
        data.append(rec)
        print(rec, flush=True)
    for addr in slots + [state]:
        call("MemFree_v2", c.c_uint64(addr))
    return data


probes = probe(216) + probe(1000)
call("ModuleUnload", mod)
call("CtxPopCurrent_v2", c.byref(ctx))
call("DevicePrimaryCtxRelease_v2", 0)
out = dict(device=gpu, ptx_sha=hashlib.sha256(ptx).hexdigest(), trials=probes)
with Path("cuda-direct-verify.json").open("x", encoding="utf8") as output:
    json.dump(out, output, indent=2)
