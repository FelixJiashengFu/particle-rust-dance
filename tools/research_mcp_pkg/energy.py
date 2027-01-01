"""Energy (particle-energy/1) bundle adapter for Research MCP."""

from __future__ import annotations

import re
from typing import Any

from research_mcp_pkg.io import (
    MAX_LISTED,
    MAX_STUDY_JSON,
    SHA256_RE,
    _bundle,
    _cut_list,
    _json,
    _nonneg_int,
    _numeric,
    _require,
    _short_str,
    _unavailable,
)

_MODES = frozenset({"hydrogen", "her", "battery", "transport"})
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _project_scalar(value: Any) -> Any:
    if value is None or type(value) is bool or _numeric(value):
        return value
    if isinstance(value, str):
        _require(len(value) <= 256)
        return value
    raise ValueError("unexpected field value in energy results")


def _project_record(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict) and len(raw) <= 64)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if key == "series":
            continue
        _require(isinstance(key, str) and bool(_KEY_RE.fullmatch(key)))
        if isinstance(val, list):
            _require(len(val) <= 32)
            out[key] = [_short_str(item, 256) for item in val]
        elif isinstance(val, dict):
            _require(len(val) <= 32)
            nested: dict[str, Any] = {}
            for nk, nv in val.items():
                _require(isinstance(nk, str) and bool(_KEY_RE.fullmatch(nk)))
                nested[nk] = _project_scalar(nv)
            out[key] = nested
        else:
            out[key] = _project_scalar(val)
    return out


def _project_record_list(raw: Any) -> tuple[list[dict[str, Any]], int]:
    _require(isinstance(raw, list) and len(raw) <= 10_000)
    total = len(raw)
    return [_project_record(item) for item in raw[:MAX_LISTED]], total


def _project_warnings(raw: Any) -> list[str]:
    _require(isinstance(raw, list) and len(raw) <= 256)
    return [_short_str(w, 512) for w in raw]


def _put_capped_list(summary: dict[str, Any], key: str, raw: Any) -> None:
    items, total = _project_record_list(raw)
    summary[key] = items
    if total > MAX_LISTED:
        summary[f"{key}_total"] = total


def _project_mode_summary(mode: str, raw: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if mode == "hydrogen":
        _put_capped_list(summary, "runs", raw.get("runs"))
        _put_capped_list(summary, "conditions", raw.get("conditions"))
    elif mode == "her":
        _put_capped_list(summary, "sites", raw.get("sites"))
        _put_capped_list(summary, "conditions", raw.get("conditions"))
    elif mode == "battery":
        eol = raw.get("eol_pct")
        _require(_numeric(eol))
        summary["eol_pct"] = eol
        _put_capped_list(summary, "cells", raw.get("cells"))
        _put_capped_list(summary, "conditions", raw.get("conditions"))
    else:
        for key in ("start", "stop", "dimensions", "cell_measure", "kbt", "charged_particles"):
            val = raw.get(key)
            _require(_numeric(val))
            summary[key] = val
        haven = raw.get("haven_ratio")
        _require(haven is None or _numeric(haven))
        summary["haven_ratio"] = haven
        _put_capped_list(summary, "fits", raw.get("fits"))
    return summary


def energy_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "energy":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "energy_summary is only available for energy bundles.",
                mode=None,
                warnings=[],
                summary=None,
            )
        raw = _json(directory, "results.json", MAX_STUDY_JSON)
        _require(raw.get("schema") == "particle-energy/1")
        mode = raw.get("mode")
        _require(isinstance(mode, str) and mode in _MODES)
        assert isinstance(mode, str)
        source_sha = raw.get("source_sha256")
        _require(isinstance(source_sha, str) and bool(SHA256_RE.fullmatch(source_sha)))
        synthetic = raw.get("synthetic")
        _require(type(synthetic) is bool)
        options = _project_record(raw.get("options", {}))
        warnings = _project_warnings(raw.get("warnings", []))
        result: dict[str, Any] = dict(
            study=study,
            study_kind="energy",
            schema="particle-energy/1",
            mode=mode,
            units=meta.get("units"),
            energy_unit=meta.get("energy_unit"),
            source_name=_short_str(raw.get("source_name"), 256),
            source_sha256=source_sha,
            lang=_short_str(raw.get("lang"), 16),
            input_rows=_nonneg_int(raw.get("input_rows")),
            synthetic=synthetic,
            options=options,
            warnings=warnings,
            summary=_project_mode_summary(mode, raw),
        )
        _cut_list(result, "warnings")
        return result
