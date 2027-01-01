"""Recover A/B representative PDB snapshots from the original, hash-matched trajectory.

Coordinates are stored as observed, without unwrapping or alignment. PDB atom
and connectivity records are retained. Cell records are supplied only for a
checked orthorhombic PBC analysis. Exact CV values refer to the source frame,
before rounding Cartesian coordinates to 0.001 angstrom for PDB.
"""

import argparse
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from landscape_cv import Axis, measure, open_trajectory, read_chunk

MAX_BYTES = 128 * 1024**2


def _read(path):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("expected a regular PDB or landscape file up to 128 MiB")
    return path.read_bytes()


def _topology(topology, meta):
    from MDAnalysis.topology.PDBParser import PDBParser

    if topology.suffix.lower() != ".pdb":
        raise ValueError("expected the original PDB topology")
    raw = _read(topology)
    if hashlib.sha256(raw).hexdigest() != meta["topology_sha256"]:
        raise ValueError("topology hash mismatch")
    lines = raw.decode("ascii").splitlines()
    if sum(line[:6].strip() == "MODEL" for line in lines) > 1:
        raise ValueError("expected a single-model PDB topology")
    atom_lines = [line for line in lines if line[:6] in ("ATOM  ", "HETATM")]
    if len(atom_lines) != meta["atoms"] or not 1 <= len(atom_lines) <= 99_999:
        raise ValueError("expected 1..99999 atoms matching the original PDB order")
    if any(len(row) < 54 or row[16] != " " for row in atom_lines):
        raise ValueError("incomplete or alternate atom records")
    with PDBParser(str(topology)) as parser:
        if parser.parse().n_atoms != len(atom_lines):
            raise ValueError("ambiguous PDB topology")
    return lines


def _selection(doc):
    meta = doc["metadata"]
    selected = doc["selection"]
    if doc["schema"] != "particle-landscape/1" or meta["schema"] != "particle-landscape-input/1":
        raise ValueError("expected native landscape and CSV provenance")
    if doc["sha256"] != meta["csv_sha256"] or meta["weights"] != "uniform" or type(meta["pbc"]) is not bool:
        raise ValueError("expected matching particle-cv metadata")
    grid = (meta["start"], meta["stop"], meta["stride"])
    if not all(type(i) is int for i in grid) or not (
        0 <= grid[0] < grid[1] <= meta["trajectory_frames"] and grid[2] > 0
    ):
        raise ValueError("invalid trajectory frame range")
    frames = range(*grid)
    i, j = selected["first_row"], selected["last_row"]
    if not (type(i) is int and type(j) is int and 0 <= i < j < len(frames)):
        raise ValueError("selection rows outside trajectory frame range")
    if (selected["first_frame"], selected["last_frame"], selected["stride"]) != (
        frames[i],
        frames[j],
        frames.step,
    ):
        raise ValueError("analysis frame grid mismatch")
    if len(frames) != meta["frames"] or j - i + 1 != doc["surface"]["count"]:
        raise ValueError("analysis frame count mismatch")
    return frames[i : j + 1]


def _representative(regions, name, selection):
    if not regions:
        raise ValueError("compare regions A and B before exporting frames")
    frame = regions["frames"][name]
    row = regions["comparison"][name]["representative"]
    if type(row) is not int or type(frame) is not int or not 0 <= row < len(selection):
        raise ValueError(f"region {name.upper()} lacks a valid representative")
    if selection[row] != frame:
        raise ValueError("representative row does not map to the recorded trajectory frame")
    return frame


def _bin(value, grid):
    lo, hi, n = grid["min"], grid["max"], grid["bins"]
    if type(n) is not int or not 2 <= n <= 512 or not math.isfinite(hi - lo) or hi <= lo:
        raise ValueError("invalid landscape grid")
    if grid["periodic"]:
        if not math.isclose(hi - lo, 360.0, rel_tol=0, abs_tol=1e-10):
            raise ValueError("expected a full angular period")
        if not lo <= value < hi:
            value = lo + (value - lo) % (hi - lo)
    elif not lo <= value <= hi:
        raise ValueError("frame coordinate outside the landscape grid")
    return int(np.searchsorted(lo + np.arange(1, n) * ((hi - lo) / n), value, side="right"))


def _coordinate(doc, region, key, xyz, box):
    spec = doc["metadata"][key]
    axis = Axis.parse(",".join(map(str, spec["atoms"])))
    if max(axis.atoms) > xyz.shape[1]:
        raise ValueError("atom index exceeds topology")
    info = axis.metadata()
    if any(spec[k] != info[k] for k in ("kind", "unit", "periodic")):
        raise ValueError("inconsistent coordinate metadata")
    grid = doc["surface"][key]
    if grid["periodic"] is not info["periodic"]:
        raise ValueError("periodicity mismatch")
    value = float(measure(axis.kind, xyz[:, np.array(axis.atoms) - 1, :], box)[0])
    if not math.isfinite(value):
        raise ValueError("undefined frame coordinate")
    if axis.kind == "dihedral":
        value = (value + 180) % 360 - 180
    i = _bin(value, grid)
    a, b = region[key + "_start"], region[key + "_end"]
    if not (type(a) is int and type(b) is int and 0 <= a < grid["bins"] and 0 <= b < grid["bins"]):
        raise ValueError("invalid region extent")
    inside = a <= i <= b if a <= b else grid["periodic"] and (i >= a or i <= b)
    if not inside:
        raise ValueError("recomputed coordinate outside recorded region")
    return value


def _pdb(lines, xyz, box, frame):
    records = [f"REMARK   1 PARTICLE/DANCE REPRESENTATIVE FRAME {frame} (ZERO BASED)"]
    if box is not None:
        lengths = "".join(f"{n:9.3f}" for n in 10 * box[0])
        if len(lengths) != 27:
            raise ValueError("periodic cell exceeds PDB field width")
        records.append(f"CRYST1{lengths}  90.00  90.00  90.00 P 1           1")
    index = 0
    for line in lines:
        if line[:6] in ("ATOM  ", "HETATM"):
            pos = "".join(f"{v:8.3f}" for v in 10 * xyz[0, index])
            if len(pos) != 24:
                raise ValueError("coordinate exceeds PDB field width")
            records.append(line[:30] + pos + line[54:])
            index += 1
        elif line[:6].strip() in ("TER", "CONECT"):
            records.append(line)
    return ("\n".join(records) + "\nEND\n").encode("ascii")


def _element(line: str) -> str:
    elem = line[76:78].strip() if len(line) >= 78 else ""
    if elem and elem.isalpha():
        return elem[0].upper() + elem[1:].lower()
    name = "".join(ch for ch in line[12:16].strip() if ch.isalpha())
    return (name[0].upper() + name[1:2].lower()) if name else "X"


def _xyz(lines, xyz, box, frame):
    atom_lines = [line for line in lines if line[:6] in ("ATOM  ", "HETATM")]
    header = [str(len(atom_lines))]
    if box is not None:
        lx, ly, lz = (10.0 * float(v) for v in box[0])
        header.append(
            f'Lattice="{lx:.6f} 0.000000 0.000000 0.000000 {ly:.6f} 0.000000 0.000000 0.000000 {lz:.6f}" '
            f'Properties=species:S:1:pos:R:3 pbc="T T T" frame={frame}'
        )
    else:
        header.append(f'Properties=species:S:1:pos:R:3 pbc="F F F" frame={frame}')
    for index, line in enumerate(atom_lines):
        x, y, z = (10.0 * float(v) for v in xyz[0, index])
        header.append(f"{_element(line)} {x:.6f} {y:.6f} {z:.6f}")
    return ("\n".join(header) + "\n").encode("ascii")


def _write_snapshot(doc, lines, region, prefix, frame, reader, dcd, stage):
    meta = doc["metadata"]
    frames = range(frame, frame + 1)
    atoms = list(range(reader.n_atoms))
    raw, _ = read_chunk(reader, dcd, frames, atoms, False)
    xyz, box = read_chunk(reader, dcd, frames, atoms, True) if meta["pbc"] else (raw, None)
    xy = {key: _coordinate(doc, region, key, xyz, box) for key in ("x", "y")}
    pdb_payload = _pdb(lines, raw, box, frame)
    pdb_name = f"{prefix}.pdb"
    (stage / pdb_name).write_bytes(pdb_payload)
    xyz_payload = _xyz(lines, raw, box, frame)
    xyz_name = f"{prefix}.xyz"
    (stage / xyz_name).write_bytes(xyz_payload)
    return dict(
        frame=frame,
        **xy,
        pdb=pdb_name,
        sha256=hashlib.sha256(pdb_payload).hexdigest(),
        xyz=xyz_name,
        xyz_sha256=hashlib.sha256(xyz_payload).hexdigest(),
    )


def _snapshot(doc, lines, name, selection, reader, dcd, stage):
    frame = _representative(doc["regions"], name, selection)
    return _write_snapshot(doc, lines, doc["regions"][name], name.upper(), frame, reader, dcd, stage)


def _cell_snapshot(doc, lines, cell_x, cell_y, cell_frame, selection, reader, dcd, stage):
    if type(cell_x) is not int or type(cell_y) is not int or type(cell_frame) is not int:
        raise ValueError("cell target requires integer cell_x, cell_y, and cell_frame")
    if cell_frame not in selection:
        raise ValueError("cell frame outside selected trajectory range")
    region = dict(x_start=cell_x, x_end=cell_x, y_start=cell_y, y_end=cell_y)
    return _write_snapshot(doc, lines, region, f"cell_{cell_x}_{cell_y}", cell_frame, reader, dcd, stage)


def export_frames(
    topology: Path,
    trajectory: Path,
    profile: Path,
    out: Path,
    target: str = "ab",
    cell_x: int | None = None,
    cell_y: int | None = None,
    cell_frame: int | None = None,
):
    if target not in ("ab", "a", "b", "cell"):
        raise ValueError(f"unsupported frame export target: {target}")
    if out.exists() or out.is_symlink():
        raise FileExistsError("choose a new output directory")
    raw = _read(profile)
    doc = json.loads(raw)
    selection = _selection(doc)
    meta = doc["metadata"]
    lines = _topology(topology, meta)
    if not trajectory.is_file():
        raise ValueError("expected the original trajectory file")
    original = trajectory.stat()
    with trajectory.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["trajectory_sha256"]:
            raise ValueError("trajectory hash mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        with open_trajectory(trajectory) as (reader, dcd):
            if reader.n_atoms != meta["atoms"] or len(reader) != meta["trajectory_frames"]:
                raise ValueError("trajectory size mismatch")
            if target == "cell":
                frames = {
                    "cell": _cell_snapshot(
                        doc, lines, cell_x, cell_y, cell_frame, selection, reader, dcd, stage
                    )
                }
            else:
                names = ("a", "b") if target == "ab" else (target,)
                frames = {name: _snapshot(doc, lines, name, selection, reader, dcd, stage) for name in names}
        current = trajectory.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != (
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
        ):
            raise ValueError("trajectory changed during extraction")
        report = dict(
            schema="particle-landscape-frames/1",
            target=target,
            profile_sha256=hashlib.sha256(raw).hexdigest(),
            topology_sha256=meta["topology_sha256"],
            trajectory_sha256=meta["trajectory_sha256"],
            csv_sha256=doc["sha256"],
            mdanalysis_version=version("MDAnalysis"),
            pbc=meta["pbc"],
            time_kind=meta.get("time_kind", "user-specified spacing"),
            frame_ps=meta["frame_ps"],
            x=meta["x"],
            y=meta["y"],
            frames=frames,
            note="Original zero-based frames. Raw PDB coordinates rounded to 0.001 angstrom; Extended XYZ uses 6 decimals. CV values use original precision. No unwrapping or alignment.",
        )
        (stage / "frames.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        stage.rename(out)
    return report


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("topology", "trajectory", "profile", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--target", choices=("ab", "a", "b", "cell"), default="ab")
    cli.add_argument("--cell-x", type=int, default=None)
    cli.add_argument("--cell-y", type=int, default=None)
    cli.add_argument("--cell-frame", type=int, default=None)
    try:
        export_frames(**vars(cli.parse_args(argv)))
    except (
        OSError,
        ValueError,
        ImportError,
        ArithmeticError,
        EOFError,
        RuntimeError,
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
