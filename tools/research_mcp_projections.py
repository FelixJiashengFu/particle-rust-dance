"""Allowlisted projections for seed summaries, non-thermo statistics, and trajectory provenance."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import bundle_contract as _contract

_numeric = _contract.is_numeric
_MAX_SPECIES = 256  # hive_core::MAX_SPECIES_COUNT
_MAX_PAIR_RESULTS = 256
_MAX_RDF_PAIRS = 32 * 33 // 2  # Upper triangle of RDF_MAX_PAIR_SPECIES.

SERIES_STATS_FIELDS = ("n", "mean", "std", "sem", "inefficiency", "drift", "drift_err", "span", "min", "max")
ORDER_PARAM_FIELDS = (
    "psi4_local_mean",
    "psi6_local_mean",
    "q4_local_mean",
    "q6_local_mean",
    "cutoff_used",
    "qualified_fraction",
    "mean_neighbors",
    "psi4_global",
    "psi6_global",
    "q4_global",
    "q6_global",
)
TRAJ_KEY_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def _nonneg_int(value: Any) -> int:
    _require(type(value) is int and value >= 0)
    assert isinstance(value, int)
    return value


def _short_str(value: Any, max_len: int = 64) -> str:
    _require(isinstance(value, str) and len(value) <= max_len)
    assert isinstance(value, str)
    return value


def _opt_num(value: Any) -> int | float | None:
    if value is None:
        return None
    _require(_numeric(value))
    return value


def _opt_nonneg_int(value: Any) -> int | None:
    return None if value is None else _nonneg_int(value)


def _req_num(value: Any) -> int | float:
    _require(_numeric(value))
    return value


def project_series_stats(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    result: dict[str, Any] = {}
    for key in SERIES_STATS_FIELDS:
        val = raw.get(key)
        if key == "drift_err":
            result[key] = _opt_num(val)
        elif key == "n":
            result[key] = _nonneg_int(val)
        else:
            result[key] = _req_num(val)
    return result


def _project_series_stats(raw: Any) -> dict[str, Any] | None:
    return None if raw is None else project_series_stats(raw)


def project_peak(raw: Any) -> dict[str, int | float] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        _require(len(raw) == 2)
        return {"q": _req_num(raw[0]), "s": _req_num(raw[1])}
    _require(isinstance(raw, dict))
    return {"q": _req_num(raw.get("q")), "s": _req_num(raw.get("s"))}


def _project_map(raw: Any, item_fn: Callable[[Any], Any], limit: int = _MAX_SPECIES) -> dict[str, Any]:
    _require(isinstance(raw, dict) and len(raw) <= limit)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        name = _short_str(key, 64)
        _require(len(name) >= 1)
        projected = item_fn(val)
        _require(projected is not None)
        out[name] = projected
    return out


def _project_diffusion_fit(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "d": _req_num(raw.get("d")),
        "slope": _req_num(raw.get("slope")),
        "intercept": _req_num(raw.get("intercept")),
        "r2": _req_num(raw.get("r2")),
        "alpha": _opt_num(raw.get("alpha")),
        "t_from": _req_num(raw.get("t_from")),
        "t_to": _req_num(raw.get("t_to")),
        "n": _nonneg_int(raw.get("n")),
    }


def _project_rdf_shells(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "first_peak_r": _req_num(raw.get("first_peak_r")),
        "first_peak_g": _req_num(raw.get("first_peak_g")),
        "first_min_r": _opt_num(raw.get("first_min_r")),
        "coordination": _opt_num(raw.get("coordination")),
    }


def project_non_thermo_stats(stats_raw: dict[str, Any], projected: dict[str, Any]) -> None:
    """Project allowlisted non-thermo statistics entries into ``projected``."""
    if "msd_fit_skip" in stats_raw:
        projected["msd_fit_skip"] = _opt_num(stats_raw["msd_fit_skip"])
    if "diffusion" in stats_raw:
        projected["diffusion"] = _project_diffusion_fit(stats_raw["diffusion"])
    if "per_species_diffusion" in stats_raw:
        val = stats_raw["per_species_diffusion"]
        projected["per_species_diffusion"] = (
            None if val is None else _project_map(val, _project_diffusion_fit)
        )
    if "rdf_shells" in stats_raw:
        projected["rdf_shells"] = _project_rdf_shells(stats_raw["rdf_shells"])
    if "pair_rdf_shells" in stats_raw:
        val = stats_raw["pair_rdf_shells"]
        projected["pair_rdf_shells"] = (
            None if val is None else _project_map(val, _project_rdf_shells, _MAX_RDF_PAIRS)
        )
    if "structure_factor_peak" in stats_raw:
        projected["structure_factor_peak"] = project_peak(stats_raw["structure_factor_peak"])
    if "pair_structure_factor_peaks" in stats_raw:
        val = stats_raw["pair_structure_factor_peaks"]
        projected["pair_structure_factor_peaks"] = (
            None if val is None else _project_map(val, project_peak, _MAX_RDF_PAIRS)
        )


def project_order_parameters(raw: Any) -> dict[str, int | float] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {k: _req_num(raw.get(k)) for k in ORDER_PARAM_FIELDS}


def project_order_history(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    latest_raw = raw.get("latest")
    latest = None
    if latest_raw is not None:
        _require(isinstance(latest_raw, dict))
        latest = {"time": _req_num(latest_raw.get("time")), "value": _req_num(latest_raw.get("value"))}
    return {
        "metric": _short_str(raw.get("metric"), 32),
        "samples_recorded": _nonneg_int(raw.get("samples_recorded")),
        "latest": latest,
        "stats": _project_series_stats(raw.get("stats")),
    }


def project_structure_factor_summary(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "q_points": _nonneg_int(raw.get("q_points")),
        "peak": project_peak(raw.get("peak")),
    }
    if "pair_peaks" in raw and raw["pair_peaks"] is not None:
        out["pair_peaks"] = _project_map(raw["pair_peaks"], project_peak, _MAX_RDF_PAIRS)
    return out


def _project_clusters(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    hist_raw = raw.get("size_histogram", [])
    _require(isinstance(hist_raw, list) and len(hist_raw) <= 256)
    hist: list[list[int]] = []
    for entry in hist_raw:
        _require(isinstance(entry, list) and len(entry) == 2)
        hist.append([_nonneg_int(entry[0]), _nonneg_int(entry[1])])
    return {
        "num_clusters": _nonneg_int(raw.get("num_clusters")),
        "noise_count": _nonneg_int(raw.get("noise_count")),
        "mean_size": _req_num(raw.get("mean_size")),
        "largest_cluster": _nonneg_int(raw.get("largest_cluster")),
        "size_histogram": hist,
    }


def _project_density_profile(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "axis": _nonneg_int(raw.get("axis")),
        "bins": _nonneg_int(raw.get("bins")),
        "segregation": _req_num(raw.get("segregation")),
        "species_count": _nonneg_int(raw.get("species_count")),
    }


def _project_materials_entry(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "axis_name": _short_str(raw.get("axis_name"), 16),
        "species_a_name": _short_str(raw.get("species_a_name"), 64),
        "species_b_name": _short_str(raw.get("species_b_name"), 64),
    }
    for k in (
        "species_a_id",
        "species_b_id",
        "species_a",
        "species_b",
        "axis",
        "bins",
        "count_a",
        "count_b",
        "pair_count",
    ):
        out[k] = _nonneg_int(raw.get(k))
    for k in ("cutoff", "axis_min", "axis_length"):
        out[k] = _req_num(raw.get(k))
    for k in ("coordination_a", "coordination_b", "overlap"):
        out[k] = _opt_num(raw.get(k))
    for k in ("aggregate_count", "largest_aggregate"):
        out[k] = _opt_nonneg_int(raw.get(k))
    return out


def _project_materials(raw: Any) -> dict[str, Any] | None:
    return None if raw is None else _project_materials_entry(raw)


def _project_materials_pairs(raw: Any) -> list[dict[str, Any]]:
    _require(isinstance(raw, list) and len(raw) <= 64)
    return [_project_materials_entry(entry) for entry in raw]


def _project_trajectory(raw: Any) -> dict[str, dict[str, int | float | None]]:
    _require(isinstance(raw, dict) and len(raw) <= 32)
    out: dict[str, dict[str, int | float | None]] = {}
    for analysis_key, scalars in raw.items():
        _require(isinstance(analysis_key, str) and bool(TRAJ_KEY_RE.fullmatch(analysis_key)))
        _require(isinstance(scalars, dict) and len(scalars) <= 64)
        projected_scalars: dict[str, int | float | None] = {}
        for metric_key, value in scalars.items():
            _require(isinstance(metric_key, str) and bool(TRAJ_KEY_RE.fullmatch(metric_key)))
            projected_scalars[metric_key] = _opt_num(value)
        out[analysis_key] = projected_scalars
    return out


def _project_pair_mix(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    return {
        "a": _nonneg_int(raw.get("a")),
        "b": _nonneg_int(raw.get("b")),
        "contacts": _nonneg_int(raw.get("contacts")),
        "fraction": _opt_num(raw.get("fraction")),
        "random_fraction": _opt_num(raw.get("random_fraction")),
        "enrichment": _opt_num(raw.get("enrichment")),
    }


def _project_nonneg_int_list(raw: Any, max_len: int) -> list[int]:
    _require(isinstance(raw, list) and len(raw) <= max_len)
    return [_nonneg_int(v) for v in raw]


def _project_mixing(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    counts = _project_nonneg_int_list(raw.get("species_counts"), _MAX_SPECIES)
    largest = _project_nonneg_int_list(raw.get("largest_by_species"), _MAX_SPECIES)
    n = len(counts)
    _require(n > 0 and len(largest) == n)
    pairs_raw = raw.get("pairs")
    _require(isinstance(pairs_raw, list) and len(pairs_raw) <= n * (n + 1) // 2)
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for entry in pairs_raw:
        pair = _project_pair_mix(entry)
        a, b = pair["a"], pair["b"]
        _require(a <= b < n and (a, b) not in seen)
        seen.add((a, b))
        if len(pairs) < _MAX_PAIR_RESULTS:
            pairs.append(pair)
    return {
        "cutoff": _req_num(raw.get("cutoff")),
        "contacts": _nonneg_int(raw.get("contacts")),
        "unlike": _nonneg_int(raw.get("unlike")),
        "unlike_fraction": _opt_num(raw.get("unlike_fraction")),
        "random_unlike": _opt_num(raw.get("random_unlike")),
        "mixing_ratio": _opt_num(raw.get("mixing_ratio")),
        "domains": _nonneg_int(raw.get("domains")),
        "largest_domain": _nonneg_int(raw.get("largest_domain")),
        "species_counts": counts,
        "largest_by_species": largest,
        "pairs": pairs,
        **({"pairs_total": len(seen)} if len(seen) > len(pairs) else {}),
    }


def _project_bonds(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    per_pair_raw = raw.get("per_pair", [])
    _require(isinstance(per_pair_raw, list) and len(per_pair_raw) <= 64)
    per_pair = []
    for item in per_pair_raw:
        _require(isinstance(item, dict))
        per_pair.append(
            {
                "pair": _short_str(item.get("pair"), 64),
                "count": _nonneg_int(item.get("count")),
                "mean_length": _req_num(item.get("mean_length")),
                "min_length": _req_num(item.get("min_length")),
                "max_length": _req_num(item.get("max_length")),
                "std_length": _req_num(item.get("std_length")),
            }
        )
    return {
        "total_bonds": _nonneg_int(raw.get("total_bonds")),
        "periodic_wrapping_bonds": _nonneg_int(raw.get("periodic_wrapping_bonds")),
        "mean_length": _opt_num(raw.get("mean_length")),
        "min_length": _opt_num(raw.get("min_length")),
        "max_length": _opt_num(raw.get("max_length")),
        "std_length": _opt_num(raw.get("std_length")),
        "per_pair": per_pair,
    }


def _project_msd_point(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "time": _req_num(raw.get("time")),
        "msd": _req_num(raw.get("msd")),
        "diffusion_coeff": _req_num(raw.get("diffusion_coeff")),
    }
    for key in ("per_species_msd", "per_species_diffusion"):
        if key in raw and raw[key] is not None:
            arr = raw[key]
            _require(isinstance(arr, list) and len(arr) <= _MAX_SPECIES)
            out[key] = [_req_num(v) for v in arr]
    return out


def _project_msd(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    raw_psd = raw.get("per_species_diffusion")
    return {
        "samples_recorded": _nonneg_int(raw.get("samples_recorded")),
        "latest": _project_msd_point(raw.get("latest")),
        "diffusion": _project_diffusion_fit(raw.get("diffusion")),
        "per_species_diffusion": None if raw_psd is None else _project_map(raw_psd, _project_diffusion_fit),
    }


def _project_rdf(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    raw_ps = raw.get("pair_shells")
    return {
        "r_max": _req_num(raw.get("r_max")),
        "bins": _nonneg_int(raw.get("bins")),
        "pair_count": _nonneg_int(raw.get("pair_count")),
        "shells": _project_rdf_shells(raw.get("shells")),
        "pair_shells": None if raw_ps is None else _project_map(raw_ps, _project_rdf_shells, _MAX_RDF_PAIRS),
    }


def _project_species_velocity(entry: Any) -> dict[str, int | float]:
    _require(isinstance(entry, dict))
    return {
        "count": _nonneg_int(entry.get("count")),
        "mass": _req_num(entry.get("mass")),
        "mean_speed": _req_num(entry.get("mean_speed")),
        "rms_speed": _req_num(entry.get("rms_speed")),
    }


def _project_velocity_histogram(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "mean_speed": _req_num(raw.get("mean_speed")),
        "rms_speed": _req_num(raw.get("rms_speed")),
        "bins": _nonneg_int(raw.get("bins")),
    }
    if raw.get("per_species") is not None:
        out["per_species"] = _project_map(raw["per_species"], _project_species_velocity)
    return out


def _project_minimization(raw: Any) -> dict[str, Any]:
    """How ``integrator: fire`` ended."""
    _require(isinstance(raw, dict))
    _require(type(raw["converged"]) is bool and type(raw["stuck"]) is bool)
    return {
        "converged": raw["converged"],
        "stuck": raw["stuck"],
        "max_force": _req_num(raw["max_force"]),
        "force_tolerance": _opt_num(raw.get("force_tolerance")),
        "force_evaluations": _nonneg_int(raw["force_evaluations"]),
    }


def project_conserved_energy(raw: Any) -> dict[str, Any]:
    """Drift of the energy less the heat of a velocity-rescaling thermostat."""
    _require(isinstance(raw, dict))
    numbers = ("initial", "latest", "exchanged", "largest_change_per_particle", "degrees_of_freedom")
    out: dict[str, Any] = {key: _req_num(raw[key]) for key in numbers}
    out["largest_change_step"] = _nonneg_int(raw["largest_change_step"])
    return out


_TOP_LEVEL_PROJECTORS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("order_parameters", project_order_parameters),
    ("order_history", project_order_history),
    ("structure_factor", project_structure_factor_summary),
    ("clusters", _project_clusters),
    ("density_profile", _project_density_profile),
    ("materials", _project_materials),
    ("materials_pairs", _project_materials_pairs),
    ("bonds", _project_bonds),
    ("msd", _project_msd),
    ("rdf", _project_rdf),
    ("velocity_histogram", _project_velocity_histogram),
    ("mixing", _project_mixing),
    ("trajectory", _project_trajectory),
    ("minimization", _project_minimization),
)


def project_seed_observables(raw: dict[str, Any], projected: dict[str, Any]) -> None:
    """Project allowlisted compact top-level observables and wall_seconds into ``projected``."""
    if "wall_seconds" in raw:
        ws = _opt_num(raw["wall_seconds"])
        _require(ws is None or ws >= 0)
        projected["wall_seconds"] = ws
    for key, projector in _TOP_LEVEL_PROJECTORS:
        if key in raw:
            projected[key] = projector(raw[key])
