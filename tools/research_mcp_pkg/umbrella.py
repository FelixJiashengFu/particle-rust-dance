"""Umbrella WHAM (particle-umbrella/1) bundle adapter for Research MCP."""

from __future__ import annotations

import re
from typing import Any

from research_mcp_pkg.io import (
    MAX_STUDY_JSON,
    SHA256_RE,
    _bundle,
    _cut_list,
    _json,
    _nonneg_int,
    _numeric,
    _opt_str,
    _require,
    _short_str,
    _unavailable,
)

_UNITS = frozenset({"nm", "angstrom", "1", "reduced"})
_WARN_RE = re.compile(r"[a-z0-9_]{1,64}")


def _project_source(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    meta_sha = raw.get("metadata_sha256")
    _require(isinstance(meta_sha, str) and bool(SHA256_RE.fullmatch(meta_sha)))
    temp = raw.get("temperature_k")
    _require(_numeric(temp) and temp > 0)
    return dict(
        generator=_short_str(raw.get("generator"), 128),
        model=_opt_str(raw.get("model"), 128),
        metadata_sha256=meta_sha,
        temperature_k=temp,
    )


def _project_overlaps(raw: Any) -> tuple[list[dict[str, Any]], float | None]:
    _require(isinstance(raw, list) and len(raw) <= 10_000)
    items: list[dict[str, Any]] = []
    min_coeff: float | None = None
    for pair in raw:
        _require(isinstance(pair, dict))
        coeff = pair.get("coefficient")
        _require(_numeric(coeff) and 0.0 <= coeff <= 1.0)
        if min_coeff is None or coeff < min_coeff:
            min_coeff = float(coeff)
        items.append(
            dict(
                left=_short_str(pair.get("left"), 64),
                right=_short_str(pair.get("right"), 64),
                coefficient=coeff,
            )
        )
    return items, min_coeff


def _project_bootstrap(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    intervals = raw.get("intervals")
    _require(isinstance(intervals, list))
    with_bounds = 0
    for item in intervals:
        _require(isinstance(item, dict))
        lower = item.get("lower_kbt")
        upper = item.get("upper_kbt")
        _require(lower is None or _numeric(lower))
        _require(upper is None or _numeric(upper))
        if lower is not None and upper is not None:
            with_bounds += 1
    return dict(
        requested=_nonneg_int(raw.get("requested")),
        solved_with_reference=_nonneg_int(raw.get("solved_with_reference")),
        block_size=_nonneg_int(raw.get("block_size")),
        seed=_nonneg_int(raw.get("seed")),
        reference_bin=_nonneg_int(raw.get("reference_bin")),
        intervals_total=len(intervals),
        intervals_with_bounds=with_bounds,
    )


def _summarize_bins(raw_bins: Any) -> dict[str, Any]:
    _require(isinstance(raw_bins, list) and 1 <= len(raw_bins) <= 100_000)
    occupied = 0
    total_count = 0
    fe_values: list[float] = []
    for b in raw_bins:
        _require(isinstance(b, dict))
        count = _nonneg_int(b.get("count"))
        prob = b.get("probability")
        _require(_numeric(prob) and prob >= 0.0)
        fe = b.get("free_energy_kbt")
        _require(fe is None or _numeric(fe))
        if count > 0:
            occupied += 1
            total_count += count
        if fe is not None:
            fe_values.append(float(fe))
    return dict(
        bin_count=len(raw_bins),
        occupied_bins=occupied,
        total_observations=total_count,
        min_free_energy_kbt=min(fe_values) if fe_values else None,
        max_free_energy_kbt=max(fe_values) if fe_values else None,
    )


def umbrella_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "umbrella":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "umbrella_summary is only available for umbrella bundles.",
                profile=None,
                warnings=[],
            )
        raw = _json(directory, "profile.json", MAX_STUDY_JSON)
        _require(raw.get("schema") == "particle-umbrella/1")
        sha = raw.get("sha256")
        _require(isinstance(sha, str) and bool(SHA256_RE.fullmatch(sha)))
        unit = raw.get("unit")
        _require(isinstance(unit, str) and unit in _UNITS)
        for num_key in ("min", "max", "tolerance", "residual", "bin_width"):
            _require(_numeric(raw.get(num_key)))
        warnings_raw = raw.get("warnings", [])
        _require(
            isinstance(warnings_raw, list)
            and len(warnings_raw) <= 32
            and all(isinstance(w, str) and bool(_WARN_RE.fullmatch(w)) for w in warnings_raw)
        )
        windows = raw.get("windows")
        _require(isinstance(windows, list))
        assert isinstance(windows, list)
        overlaps, min_overlap = _project_overlaps(raw.get("adjacent_overlap", []))
        profile: dict[str, Any] = dict(
            version=_short_str(raw.get("version"), 64),
            sha256=sha,
            source=_project_source(raw.get("source")),
            unit=unit,
            min=raw["min"],
            max=raw["max"],
            tolerance=raw["tolerance"],
            max_iterations=_nonneg_int(raw.get("max_iterations")),
            iterations=_nonneg_int(raw.get("iterations")),
            residual=raw["residual"],
            bin_width=raw["bin_width"],
            window_count=len(windows),
            min_adjacent_overlap=min_overlap,
            adjacent_overlap=overlaps,
            bootstrap=_project_bootstrap(raw.get("bootstrap")),
            **_summarize_bins(raw.get("bins")),
        )
        _cut_list(profile, "adjacent_overlap")
        return dict(
            study=study,
            study_kind="umbrella",
            schema="particle-umbrella/1",
            units=meta.get("units"),
            length_unit=meta.get("length_unit"),
            energy_unit=meta.get("energy_unit"),
            warnings=list(warnings_raw),
            profile=profile,
        )
