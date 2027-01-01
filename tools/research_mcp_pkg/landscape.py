"""Free-energy landscape (particle-landscape/1) bundle adapter for Research MCP."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from research_mcp_pkg.io import (
    MAX_STUDY_JSON,
    SHA256_RE,
    _bundle,
    _json,
    _nonneg_int,
    _numeric,
    _require,
    _short_str,
    _unavailable,
)

_WARN_RE = re.compile(r"[a-z0-9_]{1,64}")
_META_KEYS = (
    "source",
    "model",
    "x_label",
    "y_label",
    "x_unit",
    "y_unit",
    "temperature_k",
    "weight_kind",
)


def _project_axis(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    for key in ("min", "max"):
        _require(_numeric(raw.get(key)))
    periodic = raw.get("periodic")
    _require(type(periodic) is bool)
    return dict(
        min=raw["min"],
        max=raw["max"],
        bins=_nonneg_int(raw.get("bins")),
        periodic=periodic,
    )


def _project_metadata(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _META_KEYS:
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if _numeric(val) or type(val) is bool:
            out[key] = val
        elif isinstance(val, str) and len(val) <= 256:
            out[key] = val
    for axis in ("x", "y"):
        if axis not in raw:
            continue
        item = raw[axis]
        _require(isinstance(item, dict))
        label, unit, periodic = item.get("label"), item.get("unit"), item.get("periodic")
        _require(
            isinstance(label, str)
            and 0 < len(label.encode("utf-8")) <= 160
            and all(unicodedata.category(c) != "Cc" for c in label)
        )
        _require(unit in ("nm", "angstrom", "deg", "rad", "1") and type(periodic) is bool)
        out[axis] = dict(label=label, unit=unit, periodic=periodic)
        # Prefer native axis metadata over conflicting legacy flat fields.
        out.pop(f"{axis}_label", None)
        out.pop(f"{axis}_unit", None)
    return out


def _project_region(raw: Any) -> dict[str, int]:
    _require(isinstance(raw, dict))
    return {key: _nonneg_int(raw.get(key)) for key in ("x_start", "x_end", "y_start", "y_end")}


def _project_population(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    prob = raw.get("probability")
    ess = raw.get("kish_ess")
    _require(_numeric(prob) and _numeric(ess))
    return dict(
        count=_nonneg_int(raw.get("count")),
        probability=prob,
        kish_ess=ess,
    )


def _project_regions(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    comp = raw.get("comparison")
    _require(isinstance(comp, dict))
    delta_f = comp.get("delta_f_kbt")
    _require(delta_f is None or _numeric(delta_f))
    interval_raw = comp.get("interval")
    interval: dict[str, Any] | None = None
    if interval_raw is not None:
        _require(isinstance(interval_raw, dict))
        lower = interval_raw.get("lower_kbt")
        upper = interval_raw.get("upper_kbt")
        _require(lower is None or _numeric(lower))
        _require(upper is None or _numeric(upper))
        interval = dict(
            lower_kbt=lower,
            upper_kbt=upper,
            valid=_nonneg_int(interval_raw.get("valid")) if "valid" in interval_raw else None,
        )
    return dict(
        a=_project_region(raw.get("a")),
        b=_project_region(raw.get("b")),
        comparison=dict(
            a=_project_population(comp.get("a")),
            b=_project_population(comp.get("b")),
            delta_f_kbt=delta_f,
            interval=interval,
        ),
    )


def _project_surface(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    for num_key in ("kish_ess", "low_ess_mass", "max_weight_fraction"):
        _require(_numeric(raw.get(num_key)))
    split_tv = raw.get("split_tv")
    _require(split_tv is None or _numeric(split_tv))
    return dict(
        x=_project_axis(raw.get("x")),
        y=_project_axis(raw.get("y")),
        count=_nonneg_int(raw.get("count")),
        positive_count=_nonneg_int(raw.get("positive_count")),
        kish_ess=raw["kish_ess"],
        split_tv=split_tv,
        occupied_cells=_nonneg_int(raw.get("occupied_cells")),
        components=_nonneg_int(raw.get("components")),
        low_ess_mass=raw["low_ess_mass"],
        max_weight_fraction=raw["max_weight_fraction"],
    )


def landscape_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "landscape":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "landscape_summary is only available for landscape bundles.",
                surface=None,
                regions=None,
                warnings=[],
            )
        raw = _json(directory, "landscape.json", MAX_STUDY_JSON)
        _require(raw.get("schema") == "particle-landscape/1")
        sha = raw.get("sha256")
        _require(isinstance(sha, str) and bool(SHA256_RE.fullmatch(sha)))
        meta_sha = raw.get("metadata_sha256")
        _require(meta_sha is None or (isinstance(meta_sha, str) and bool(SHA256_RE.fullmatch(meta_sha))))
        warnings_raw = raw.get("warnings", [])
        _require(
            isinstance(warnings_raw, list)
            and len(warnings_raw) <= 32
            and all(isinstance(w, str) and bool(_WARN_RE.fullmatch(w)) for w in warnings_raw)
        )
        return dict(
            study=study,
            study_kind="landscape",
            schema="particle-landscape/1",
            version=_short_str(raw.get("version"), 64),
            units=meta.get("units"),
            sha256=sha,
            metadata_sha256=meta_sha,
            metadata=_project_metadata(raw.get("metadata")),
            warnings=list(warnings_raw),
            surface=_project_surface(raw.get("surface")),
            regions=_project_regions(raw.get("regions")),
        )
