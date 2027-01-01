"""Fluid state and viscosity (particle-fluid-*/1) bundle adapter for Research MCP."""

from __future__ import annotations

from typing import Any

from research_mcp_pkg.io import (
    MAX_LISTED,
    MAX_STUDY_JSON,
    _bundle,
    _cut_list,
    _json,
    _nonneg_int,
    _numeric,
    _require,
    _short_str,
    _unavailable,
)

_STATE_SCHEMA = "particle-fluid-state/1"
_VISC_SCHEMA = "particle-fluid-viscosity/1"
_RESPONSE_ESTIMATES = (
    "density",
    "potential_per_particle",
    "enthalpy_per_particle",
    "compressibility",
    "expansion",
    "heat_capacity",
    "internal_pressure",
    "kinetic_temperature",
)


def _project_estimate(raw: Any) -> dict[str, float | None]:
    _require(isinstance(raw, dict))
    value = raw.get("value")
    sem = raw.get("sem")
    _require(value is None or _numeric(value))
    _require(sem is None or _numeric(sem))
    return dict(value=value, sem=sem)


def _project_warnings(raw: Any) -> list[str]:
    _require(isinstance(raw, list) and len(raw) <= 256)
    return [_short_str(w, 512) for w in raw]


def _project_state_summary(raw: dict[str, Any]) -> dict[str, Any]:
    for key in ("temperature", "pressure"):
        _require(_numeric(raw.get(key)))
    resp_raw = raw.get("response")
    _require(isinstance(resp_raw, dict))
    assert isinstance(resp_raw, dict)
    response: dict[str, Any] = {k: _project_estimate(resp_raw.get(k)) for k in _RESPONSE_ESTIMATES}
    response["samples"] = _nonneg_int(resp_raw.get("samples"))
    response["blocks"] = _nonneg_int(resp_raw.get("blocks"))
    for num_key in ("inefficiency", "independent_per_run"):
        _require(_numeric(resp_raw.get(num_key)))
        response[num_key] = resp_raw[num_key]
    rhat = resp_raw.get("volume_rhat")
    _require(rhat is None or _numeric(rhat))
    response["volume_rhat"] = rhat

    runs_raw = raw.get("runs")
    _require(isinstance(runs_raw, list))
    assert isinstance(runs_raw, list)
    runs: list[dict[str, Any]] = []
    for run in runs_raw[:MAX_LISTED]:
        _require(isinstance(run, dict))
        density = run.get("density")
        drift = run.get("drift")
        _require(_numeric(density) and (drift is None or _numeric(drift)))
        runs.append(
            dict(
                seed=_nonneg_int(run.get("seed")),
                density=density,
                drift=drift,
                attempted=_nonneg_int(run.get("attempted")),
                accepted=_nonneg_int(run.get("accepted")),
                too_small=_nonneg_int(run.get("too_small")),
            )
        )
    out: dict[str, Any] = dict(
        temperature=raw["temperature"],
        pressure=raw["pressure"],
        response=response,
        runs=runs,
    )
    if len(runs_raw) > MAX_LISTED:
        out["runs_total"] = len(runs_raw)
    return out


def _project_diffusion(raw: Any) -> list[dict[str, Any]]:
    _require(isinstance(raw, list) and len(raw) <= 64)
    out: list[dict[str, Any]] = []
    for item in raw:
        _require(isinstance(item, dict))
        inf = item.get("infinite")
        per_run_raw = item.get("per_run", [])
        _require(isinstance(per_run_raw, list) and all(_numeric(v) for v in per_run_raw))
        entry: dict[str, Any] = dict(
            species=_short_str(item.get("species"), 64),
            periodic=_project_estimate(item.get("periodic")),
            late_change=_project_estimate(item.get("late_change")),
            infinite=_project_estimate(inf) if inf is not None else None,
            per_run=list(per_run_raw[:MAX_LISTED]),
        )
        if len(per_run_raw) > MAX_LISTED:
            entry["per_run_total"] = len(per_run_raw)
        out.append(entry)
    return out


def _project_viscosity_summary(raw: dict[str, Any]) -> dict[str, Any]:
    for key in ("density", "volume", "target_temperature", "correlation_window"):
        _require(_numeric(raw.get(key)))
    runs_raw = raw.get("runs")
    _require(isinstance(runs_raw, list))
    assert isinstance(runs_raw, list)
    runs: list[dict[str, Any]] = []
    for run in runs_raw[:MAX_LISTED]:
        _require(isinstance(run, dict))
        for k in ("temperature", "pressure", "energy_drift_per_kt", "viscosity"):
            _require(run.get(k) is None or _numeric(run.get(k)))
        runs.append(
            dict(
                seed=_nonneg_int(run.get("seed")),
                temperature=run.get("temperature"),
                pressure=run.get("pressure"),
                energy_drift_per_kt=run.get("energy_drift_per_kt"),
                viscosity=run.get("viscosity"),
            )
        )
    out: dict[str, Any] = dict(
        density=raw["density"],
        volume=raw["volume"],
        target_temperature=raw["target_temperature"],
        temperature=_project_estimate(raw.get("temperature")),
        pressure=_project_estimate(raw.get("pressure")),
        energy_averaging_steps=_nonneg_int(raw.get("energy_averaging_steps")),
        viscosity=_project_estimate(raw.get("viscosity")),
        correlation_window=raw["correlation_window"],
        late_change=_project_estimate(raw.get("late_change")),
        diffusion=_project_diffusion(raw.get("diffusion", [])),
        runs=runs,
    )
    if len(runs_raw) > MAX_LISTED:
        out["runs_total"] = len(runs_raw)
    return out


def fluid_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "fluid":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "fluid_summary is only available for fluid bundles.",
                mode=None,
                warnings=[],
                summary=None,
            )
        raw = _json(directory, "summary.json", MAX_STUDY_JSON)
        schema = raw.get("schema")
        _require(schema in (_STATE_SCHEMA, _VISC_SCHEMA))
        mode = "state" if schema == _STATE_SCHEMA else "viscosity"
        warnings = _project_warnings(raw.get("warnings", []))
        summary = _project_state_summary(raw) if mode == "state" else _project_viscosity_summary(raw)
        result: dict[str, Any] = dict(
            study=study,
            study_kind="fluid",
            schema=schema,
            mode=mode,
            version=_short_str(raw.get("version"), 64),
            name=_short_str(raw.get("name"), 256),
            units=meta.get("units"),
            config_sha256=meta.get("config_sha256"),
            backend=_short_str(raw.get("backend"), 32),
            particles=_nonneg_int(raw.get("particles")),
            dimensions=_nonneg_int(raw.get("dimensions")),
            equilibration_steps=_nonneg_int(raw.get("equilibration_steps")),
            sampled_steps=_nonneg_int(raw.get("sampled_steps")),
            sample_every=_nonneg_int(raw.get("sample_every")),
            warnings=warnings,
            summary=summary,
        )
        _cut_list(result, "warnings")
        return result
