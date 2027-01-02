"""Regenerate or verify the built-in Particle/Dance PTX using NVIDIA NVRTC (no GPU needed)."""

import argparse
import ctypes as ct
import gzip
import hashlib
import importlib.util
import os
import re
import sys
import sysconfig
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "crates/hive-app/src/studio/engines/cuda"
GPU_FLAGS_RS = REPO_ROOT / "crates/hive-core/src/gpu_flags.rs"
UNITS = ("layout", "motion", "grid", "potentials", "manybody", "ewald", "forces")
KERNELS = (
    "clear_cells",
    "drift_and_bin",
    "pack_cells",
    "coordination",
    "angular",
    "forces",
    "fluid_1",
    "fluid_4",
    "fluid_8",
    "fluid_16",
    "totals",
    "bath",
    "fourier",
    "field",
)
PAIR_FLAG_MAP = {
    "PAIR_LENNARD_JONES": "LJ",
    "PAIR_MORSE": "MORSE",
    "PAIR_TERSOFF_SIMPLE": "TERSOFF",
    "PAIR_YUKAWA": "YUKAWA",
    "PAIR_WCA": "WCA",
    "PAIR_BUCKINGHAM": "BUCK",
    "PAIR_HARMONIC": "HARM",
    "PAIR_MIE": "MIE",
    "PAIR_GAUSSIAN": "GAUSS",
    "PAIR_STILLINGER_WEBER": "SW",
    "PAIR_COORDINATION": "COORD",
    "PAIR_COULOMB": "COUL",
    "PAIR_SUTTON_CHEN": "METAL",
}


def source():
    units = []
    for name in UNITS:
        filename = name + ".cuh"
        units.append('#line 1 "' + filename + '"\n' + (ROOT / filename).read_text(encoding="utf-8"))
    return ("\n".join(units) + "\n").encode("utf-8")


def parse_rust_flags():
    text = GPU_FLAGS_RS.read_text(encoding="utf-8")
    flags = {}
    for name, shift in re.findall(r"pub const ([A-Z0-9_]+): u32 = 1 << (\d+);", text):
        flags[name] = 1 << int(shift)
    return flags


def parse_cuda_enum(path, enum_name):
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"enum\s+{enum_name}\s*:\s*U32\s*\{{([^}}]+)\}}", text)
    if not match:
        raise ValueError(f"Missing enum {enum_name} in {path.name}")
    values = {}
    for name, raw in re.findall(r"([A-Z0-9_]+)\s*=\s*(\d+)", match.group(1)):
        values[name] = int(raw)
    return values


def verify_gpu_flags():
    rust_flags = parse_rust_flags()
    pair_enum = parse_cuda_enum(ROOT / "potentials.cuh", "Flag")
    indiv_enum = parse_cuda_enum(ROOT / "forces.cuh", "IndivFlag")

    expected_pairs = {cuda_name: rust_flags[rust_name] for rust_name, cuda_name in PAIR_FLAG_MAP.items()}
    if pair_enum != expected_pairs:
        raise ValueError(f"CUDA Flag enum mismatch vs gpu_flags.rs: {pair_enum} != {expected_pairs}")

    expected_indiv = {k: v for k, v in rust_flags.items() if k.startswith("INDIV_")}
    if indiv_enum != expected_indiv:
        raise ValueError(f"CUDA IndivFlag enum mismatch vs gpu_flags.rs: {indiv_enum} != {expected_indiv}")


def find_linux_nvrtc():
    spec = importlib.util.find_spec("nvidia.cuda_nvrtc")
    if spec and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            candidate = Path(base) / "lib" / "libnvrtc.so.12"
            if candidate.is_file():
                return str(candidate)
    for key in ("platlib", "purelib"):
        base = sysconfig.get_path(key)
        if base:
            candidate = Path(base) / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
            if candidate.is_file():
                return str(candidate)
    return "libnvrtc.so.12"


def compile_ptx(text, library):
    if os.name == "nt":
        path = Path(sys.prefix) / "Lib/site-packages/nvidia/cuda_nvrtc/bin"
        if library:
            path = Path(library).resolve().parent
        os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")
        with os.add_dll_directory(str(path)):
            nvrtc = ct.WinDLL(library or str(path / "nvrtc64_120_0.dll"))
            return invoke(nvrtc, text)
    return invoke(ct.CDLL(library or find_linux_nvrtc()), text)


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


def validate_ptx(ptx):
    if not ptx.endswith(b"\0") or b".target sm_75" not in ptx:
        raise ValueError("Incomplete PTX or wrong GPU target")
    missing = [name for name in KERNELS if f".entry {name}(".encode("ascii") not in ptx]
    if missing:
        raise ValueError(f"Missing expected CUDA kernel entries: {', '.join(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc", help="Absolute path to the chosen NVRTC library")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check source and PTX hashes only")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compile all CUDA headers with NVRTC and verify exact parity with studio.ptx.gz and studio.sha256",
    )
    args = parser.parse_args()
    verify_gpu_flags()
    text = source()
    binary = ROOT / "studio.ptx.gz"
    manifest = ROOT / "studio.sha256"
    if args.verify:
        blob = binary.read_bytes()
    else:
        blob = gzip.compress(compile_ptx(text, args.nvrtc), compresslevel=9, mtime=0)
    ptx = gzip.decompress(blob)
    validate_ptx(ptx)
    hashes = f"{hashlib.sha256(text).hexdigest()}  source\n{hashlib.sha256(ptx).hexdigest()}  ptx\n"
    if args.verify or args.check:
        if hashes != manifest.read_text("ascii"):
            raise ValueError("Rebuild CUDA PTX after modifying the kernels")
        if args.check:
            committed_ptx = gzip.decompress(binary.read_bytes())
            if ptx != committed_ptx:
                raise ValueError("Compiled PTX differs from committed studio.ptx.gz; rebuild with NVRTC 12.9")
    else:
        binary.write_bytes(blob)
        manifest.write_text(hashes, encoding="ascii", newline="\n")
    print(hashes, f"PTX {len(ptx)} bytes, compressed {len(blob)} bytes, {len(KERNELS)} kernels verified")


if __name__ == "__main__":
    main()
