"""Regenerate the built-in Particle/Dance PTX using NVIDIA NVRTC (no GPU needed)."""

import argparse
import ctypes as ct
import gzip
import hashlib
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "crates/hive-app/src/studio/engines/cuda"
FLAGS_RS = REPO_ROOT / "crates/hive-core/src/gpu_flags.rs"
GENERATED_FLAGS = ROOT / "generated_flags.cuh"
UNITS = ("generated_flags", "layout", "motion", "grid", "potentials", "manybody", "ewald", "forces")
CUDA_FLAG_TABLES = (
    ("PAIR_FLAG_TABLE", "Pairwise interaction bitflags (`PairInteractionGpu::meta[0]`)"),
    ("INDIV_FLAG_TABLE", "Individual force bitflags (`SpeciesGpu::convert_meta[1]`)"),
    ("COORD_MODE_TABLE", "Coordination modes (`SimUniformsGpu::flags[2]` bits 0..1)"),
    ("SIM_FLAG_TABLE", "Simulation mode bitflags (`SimUniformsGpu::flags[2]`)"),
)
CONST_RE = re.compile(r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*u32\s*=\s*([^;]+);")
TABLE_RE = re.compile(
    r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*&\[\(&str,\s*u32\)\]\s*=\s*&\[(.*?)\];",
    re.DOTALL,
)
ENTRY_RE = re.compile(r'\(\s*"([A-Z0-9_]+)"\s*,\s*([A-Z0-9_]+)\s*\)')


def eval_u32_expr(expr, values):
    total = 0
    for part in expr.split("|"):
        token = part.strip()
        if "<<" in token:
            lhs, rhs = (item.strip() for item in token.split("<<", 1))
            total |= int(lhs, 0) << int(rhs, 0)
        elif token in values:
            total |= values[token]
        else:
            total |= int(token, 0)
    return total


def parse_gpu_flags():
    text = FLAGS_RS.read_text(encoding="utf-8")
    values = {}
    for name, expr in CONST_RE.findall(text):
        values[name] = eval_u32_expr(expr, values)
    tables = {}
    for table_name, body in TABLE_RE.findall(text):
        tables[table_name] = [(label, values[ident]) for label, ident in ENTRY_RE.findall(body)]
    return tables


def render_generated_flags():
    tables = parse_gpu_flags()
    lines = ["// AUTO-GENERATED from crates/hive-core/src/gpu_flags.rs by compile-studio-cuda.py"]
    for table_name, comment in CUDA_FLAG_TABLES:
        entries = tables.get(table_name)
        if not entries:
            raise ValueError(f"Missing or empty {table_name} in {FLAGS_RS}")
        lines.append(f"// {comment}")
        for name, value in entries:
            lines.append(f"static constexpr unsigned int {name} = {value}u;")
    return "\n".join(lines) + "\n"


def source():
    units = []
    for name in UNITS:
        filename = name + ".cuh"
        units.append('#line 1 "' + filename + '"\n' + (ROOT / filename).read_text(encoding="utf-8"))
    return ("\n".join(units) + "\n").encode("utf-8")


def compile_ptx(text, library):
    if os.name == "nt":
        path = Path(sys.prefix) / "Lib/site-packages/nvidia/cuda_nvrtc/bin"
        if library:
            path = Path(library).resolve().parent
        os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")
        with os.add_dll_directory(str(path)):
            nvrtc = ct.WinDLL(library or str(path / "nvrtc64_120_0.dll"))
            return invoke(nvrtc, text)
    return invoke(ct.CDLL(library or "libnvrtc.so.12"), text)


def check(code):
    if code:
        raise RuntimeError(f"NVRTC call returned {code}")


def invoke(nvrtc, text):
    handle = ct.c_void_p()
    major, minor = ct.c_int(), ct.c_int()
    check(nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    print(f"NVRTC {major.value}.{minor.value}")
    check(nvrtc.nvrtcCreateProgram(ct.byref(handle), text, b"particle.cu", 0, None, None))
    options = [b"--std=c++17", b"--gpu-architecture=compute_75", b"--fmad=false"]
    flags = (ct.c_char_p * len(options))(*options)
    try:
        result = nvrtc.nvrtcCompileProgram(handle, len(options), flags)
        size = ct.c_size_t()
        check(nvrtc.nvrtcGetProgramLogSize(handle, ct.byref(size)))
        log = ct.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetProgramLog(handle, log))
        if log.value:
            print(log.value.decode(errors="replace"))
        check(result)
        check(nvrtc.nvrtcGetPTXSize(handle, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetPTX(handle, ptx))
        return ptx.value + b"\0"
    finally:
        check(nvrtc.nvrtcDestroyProgram(ct.byref(handle)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc", help="Absolute path to the chosen NVRTC library")
    parser.add_argument("--verify", action="store_true", help="Check source and PTX hashes only")
    args = parser.parse_args()
    expected_flags = render_generated_flags()
    if args.verify:
        if not GENERATED_FLAGS.exists() or GENERATED_FLAGS.read_text(encoding="utf-8") != expected_flags:
            raise ValueError("Regenerate CUDA generated_flags.cuh after modifying gpu_flags.rs")
    else:
        GENERATED_FLAGS.write_text(expected_flags, encoding="utf-8", newline="\n")
    text = source()
    binary = ROOT / "studio.ptx.gz"
    manifest = ROOT / "studio.sha256"
    if args.verify:
        blob = binary.read_bytes()
    else:
        blob = gzip.compress(compile_ptx(text, args.nvrtc), compresslevel=9, mtime=0)
    ptx = gzip.decompress(blob)
    if not ptx.endswith(b"\0") or b".target sm_75" not in ptx or b".entry fluid_8(" not in ptx:
        raise ValueError("Incomplete PTX or wrong GPU target")
    hashes = f"{hashlib.sha256(text).hexdigest()}  source\n{hashlib.sha256(ptx).hexdigest()}  ptx\n"
    if args.verify:
        if hashes != manifest.read_text("ascii"):
            raise ValueError("Rebuild CUDA PTX after modifying the kernels")
    else:
        binary.write_bytes(blob)
        manifest.write_text(hashes, encoding="ascii", newline="\n")
    print(hashes, f"PTX {len(ptx)} bytes, compressed {len(blob)} bytes")


if __name__ == "__main__":
    main()
