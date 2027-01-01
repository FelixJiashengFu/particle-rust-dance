"""Allowlisted per-seed provenance, analytics-params, trajectory-analyses, and runtime-override projectors."""

from __future__ import annotations

from typing import Any

from bundle_kinds import MD_BACKENDS
from research_mcp_pkg.io import (
    _nonneg_int,
    _numeric,
    _opt_str,
    _require,
    _short_str,
    _validate_params,
)
from research_mcp_projections import TRAJ_KEY_RE

SIM_OVERRIDE_NUM_FIELDS = (
    "dt",
    "max_velocity",
    "max_force",
    "target_velocity",
    "target_velocity_strength",
    "langevin_gamma",
    "target_pressure",
    "barostat_tau",
    "compressibility",
    "wall_sigma",
    "wall_epsilon",
    "cutoff_r",
    "cutoff_d",
)
SIM_OVERRIDE_INT_FIELDS = ("passes_per_frame", "barostat_every")
SIM_OVERRIDE_STR_FIELDS = ("boundary", "integrator", "thermostat", "barostat")


def _opt_num(value: Any) -> int | float | None:
    if value is None:
        return None
    _require(_numeric(value))
    return value


def _req_num(value: Any) -> int | float:
    _require(_numeric(value))
    return value


def _opt_nonneg_int(value: Any) -> int | None:
    return None if value is None else _nonneg_int(value)


def project_materials_options(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "species_a": _nonneg_int(raw["species_a"]),
        "species_b": _nonneg_int(raw["species_b"]),
        "cutoff": _req_num(raw["cutoff"]),
        "axis": _nonneg_int(raw["axis"]),
        "bins": _nonneg_int(raw["bins"]),
    }


def project_analytics_params(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    for fk in ("stats_discard", "msd_fit_skip", "rdf_r_max", "dbscan_radius"):
        _require(_numeric(raw[fk]))
    sp_filter = raw.get("dbscan_species_filter")
    if sp_filter is not None:
        _require(isinstance(sp_filter, list) and len(sp_filter) <= 64)
        sp_filter = [_nonneg_int(x) for x in sp_filter]
    pairs_raw = raw.get("materials_pairs", [])
    _require(isinstance(pairs_raw, list) and len(pairs_raw) <= 64)
    return {
        "stats_discard": raw["stats_discard"],
        "msd_fit_skip": raw["msd_fit_skip"],
        "rdf_r_max": raw["rdf_r_max"],
        "rdf_bins": _nonneg_int(raw["rdf_bins"]),
        "sq_q_points": _nonneg_int(raw["sq_q_points"]),
        "density_axis": _nonneg_int(raw["density_axis"]),
        "density_bins": _nonneg_int(raw["density_bins"]),
        "velocity_bins": _nonneg_int(raw["velocity_bins"]),
        "dbscan_radius": raw["dbscan_radius"],
        "dbscan_min_points": _nonneg_int(raw["dbscan_min_points"]),
        "dbscan_species_filter": sp_filter,
        "max_heavy_particles": _nonneg_int(raw["max_heavy_particles"]),
        "materials": project_materials_options(raw.get("materials")),
        "materials_pairs": [project_materials_options(m) for m in pairs_raw],
    }


def _sanitize_traj_value(value: Any, depth: int = 0) -> Any:
    _require(depth <= 4)
    if value is None or type(value) is bool:
        return value
    if _numeric(value):
        return value
    if isinstance(value, str):
        return _short_str(value, 128)
    if isinstance(value, list):
        _require(len(value) <= 64)
        return [_sanitize_traj_value(item, depth + 1) for item in value]
    if isinstance(value, dict):
        _require(len(value) <= 64)
        out: dict[str, Any] = {}
        for k, v in value.items():
            _require(isinstance(k, str) and bool(TRAJ_KEY_RE.fullmatch(k)))
            out[k] = _sanitize_traj_value(v, depth + 1)
        return out
    raise ValueError("invalid trajectory_analyses value")


def project_trajectory_analyses(raw: Any) -> dict[str, Any] | None:
    """Validate and project ``provenance.trajectory_analyses`` with strict bounds."""
    if raw is None:
        return None
    _require(isinstance(raw, dict) and len(raw) <= 32)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        _require(isinstance(key, str) and bool(TRAJ_KEY_RE.fullmatch(key)))
        out[key] = _sanitize_traj_value(val, depth=1)
    return out


def combined_analysis_params(
    analytics_params: dict[str, Any] | None,
    trajectory_analyses: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Mirror ``crates/hive-app/src/experiment/trajectory_compat.rs::combined_analysis_params``."""
    ta = trajectory_analyses if trajectory_analyses else None
    if analytics_params is not None and ta is not None:
        return {"analytics_params": analytics_params, "trajectory_analyses": ta}
    if analytics_params is not None:
        return analytics_params
    if ta is not None:
        return {"trajectory_analyses": ta}
    return None


def _project_sim_overrides(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {}
    for key in SIM_OVERRIDE_NUM_FIELDS:
        if key in raw:
            out[key] = _opt_num(raw[key])
    for key in SIM_OVERRIDE_INT_FIELDS:
        if key in raw:
            out[key] = _opt_nonneg_int(raw[key])
    for key in SIM_OVERRIDE_STR_FIELDS:
        if key in raw:
            out[key] = _opt_str(raw[key], 32)
    return out


def project_runtime_overrides(raw: Any) -> dict[str, Any] | None:
    """Validate and project ``provenance.overrides`` (``RuntimeOverrides``)."""
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {}
    if "sim" in raw:
        out["sim"] = _project_sim_overrides(raw["sim"])
    if "params" in raw:
        out["params"] = _validate_params(raw["params"])
    return out


def project_seed_provenance(prov_raw: Any, seed: int) -> dict[str, Any]:
    """Validate and project per-seed ``provenance`` while redacting ``config_path``."""
    _require(isinstance(prov_raw, dict))
    _require(type(prov_raw["seed"]) is int and prov_raw["seed"] == seed)
    _require(prov_raw["backend"] in MD_BACKENDS)
    _require(_numeric(prov_raw["dt"]) and type(prov_raw["annealing"]) is bool)
    provenance: dict[str, Any] = dict(
        schema_version=_short_str(prov_raw["schema_version"]),
        app_version=_short_str(prov_raw["app_version"]),
        seed=prov_raw["seed"],
        dt=prov_raw["dt"],
        backend=prov_raw["backend"],
        annealing=prov_raw["annealing"],
    )
    if "preset_id" in prov_raw:
        provenance["preset_id"] = _opt_str(prov_raw["preset_id"], 128)
    if "analytics_params" in prov_raw:
        provenance["analytics_params"] = project_analytics_params(prov_raw["analytics_params"])
    if "overrides" in prov_raw:
        provenance["overrides"] = project_runtime_overrides(prov_raw["overrides"])
    if "kinetic_only_pressure_through_step" in prov_raw:
        kstep = prov_raw["kinetic_only_pressure_through_step"]
        _require(kstep is None or (type(kstep) is int and 0 <= kstep < 2**64))
        provenance["kinetic_only_pressure_through_step"] = kstep
    if "trajectory_analyses" in prov_raw:
        provenance["trajectory_analyses"] = project_trajectory_analyses(prov_raw["trajectory_analyses"])
    return provenance
