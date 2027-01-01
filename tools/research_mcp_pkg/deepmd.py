"""DeePMD (cyclohexane-se-a/1) bundle adapter for Research MCP."""

from __future__ import annotations

import csv
import statistics
from typing import Any

from research_mcp_pkg.io import (
    MAX_CSV,
    MAX_JSON,
    SHA256_RE,
    _bundle,
    _json,
    _nonneg_int,
    _numeric,
    _read,
    _require,
    _short_str,
    _unavailable,
)

_OBS_HEADER = (
    "step",
    "time_fs",
    "potential_eV",
    "kinetic_eV",
    "total_eV",
    "delta_total_meV",
    "internal_K",
    "mean_cc_A",
)
_OBS_HEADER_WITH_CHAIR = (*_OBS_HEADER, "chair")


def _project_deepmd_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    _require(raw.get("format") == "cyclohexane-se-a/1")
    model_sha = raw.get("model_sha256")
    _require(isinstance(model_sha, str) and bool(SHA256_RE.fullmatch(model_sha)))
    frames = raw.get("frames")
    _require(type(frames) is int and frames >= 1)
    timestep = raw.get("timestep_fs")
    _require(_numeric(timestep) and isinstance(timestep, (int, float)) and timestep > 0)
    initial_k = raw.get("initial_internal_K")
    _require(_numeric(initial_k) and isinstance(initial_k, (int, float)) and initial_k >= 0)
    units_raw = raw.get("units")
    _require(
        isinstance(units_raw, dict)
        and units_raw.get("x") == "angstrom"
        and units_raw.get("f") == "eV/angstrom"
        and units_raw.get("energy") == "eV"
    )
    return dict(
        format="cyclohexane-se-a/1",
        model_sha256=model_sha,
        reference=_short_str(raw.get("reference"), 128),
        domain=_short_str(raw.get("domain"), 512),
        frames=frames,
        timestep_fs=timestep,
        internal_dof=_nonneg_int(raw.get("internal_dof")),
        initial_internal_K=initial_k,
        units={"x": "angstrom", "f": "eV/angstrom", "energy": "eV"},
        method=_short_str(raw.get("method"), 64),
    )


def _parse_obs_row(record: list[str], header: tuple[str, ...]) -> dict[str, int | float]:
    _require(len(record) == len(header) and all(len(v) <= 64 for v in record))
    _require(record[0].isascii() and record[0].isdigit())
    row: dict[str, int | float] = {"step": int(record[0])}
    for key, val_str in zip(header[1:], record[1:], strict=True):
        val = float(val_str)
        _require(_numeric(val))
        row[key] = val
    return row


def _summarize_observables(directory: int, expected_frames: int) -> dict[str, Any]:
    first_row: dict[str, int | float] | None = None
    last_row: dict[str, int | float] | None = None
    count = 0
    with _read(directory, "observables.csv", MAX_CSV) as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        # Earlier cyclohexane-se-a/1 exports predate the chair coordinate.
        _require(header in (_OBS_HEADER, _OBS_HEADER_WITH_CHAIR))
        series: dict[str, list[float]] = {col: [] for col in header[2:]}
        for record in reader:
            _require(count < expected_frames)
            row = _parse_obs_row(record, header)
            if first_row is None:
                first_row = row
            last_row = row
            count += 1
            for col, values in series.items():
                values.append(float(row[col]))
    _require(count == expected_frames and first_row is not None and last_row is not None)
    stats = {
        col: {
            "min": min(vals),
            "max": max(vals),
            "mean": statistics.fmean(vals),
        }
        for col, vals in series.items()
    }
    return dict(frames=count, initial=first_row, final=last_row, stats=stats)


def deepmd_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "deepmd":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "deepmd_summary is only available for deepmd bundles.",
                metadata=None,
                observables=None,
            )
        metadata = _project_deepmd_metadata(_json(directory, "metadata.json", MAX_JSON))
        observables = _summarize_observables(directory, metadata["frames"])
        return dict(
            study=study,
            study_kind="deepmd",
            units=meta.get("units"),
            length_unit=meta.get("length_unit"),
            energy_unit=meta.get("energy_unit"),
            steps=meta.get("steps"),
            metadata=metadata,
            observables=observables,
        )
