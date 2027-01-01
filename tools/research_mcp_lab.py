"""Lab study equilibration parsing, caveat aggregation, and seed summary helpers for research_mcp."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

import bundle_contract as _contract

_numeric = _contract.is_numeric

LAB_EQUILIBRATION_STATUSES = frozenset({"equilibrated", "inconclusive", "not_equilibrated"})
LAB_OBSERVABLE_KEYS = ("temperature", "potential_per_site")
LAB_OBSERVABLE_SUMMARY_FLOAT_FIELDS = (
    "rhat",
    "rhat_bulk",
    "rhat_folded",
    "max_abs_drift_z",
    "min_n_eff",
    "mean_g",
)
LAB_WARNING_RE = re.compile(r"[a-z0-9_:-]{1,64}")
METRIC_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
LAB_WORST_METRIC_ALIASES = {"angle_rms": "angle_rms_deg", "energy_per_site": "potential_per_site"}


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def _nonneg_int(value: object) -> int:
    _require(type(value) is int and value >= 0)
    assert type(value) is int
    return value


def _short_str(value: object, maximum: int = 256) -> str:
    _require(isinstance(value, str) and 1 <= len(value) <= maximum)
    assert isinstance(value, str)
    return value


def parse_optional_float(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 64)
    assert isinstance(raw, str)
    val = float(raw)
    _require(math.isfinite(val))
    return val


def parse_optional_prob(raw: object) -> float | None:
    val = parse_optional_float(raw)
    if val is not None:
        _require(0.0 <= val <= 1.0)
    return val


def parse_optional_int(raw: object) -> int | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 32 and raw.isascii() and raw.isdigit())
    assert isinstance(raw, str)
    return int(raw)


def parse_optional_bool(raw: object) -> bool | None:
    if raw is None or raw == "":
        return None
    _require(raw in ("true", "false"))
    return raw == "true"


def parse_optional_lab_warnings(raw: object) -> list[str] | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and len(raw) <= 1024)
    assert isinstance(raw, str)
    if raw == "":
        return []
    parts = raw.split(";")
    _require(len(parts) <= 32 and all(LAB_WARNING_RE.fullmatch(p) for p in parts))
    return parts


def parse_optional_lab_status(raw: object) -> str | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and raw in LAB_EQUILIBRATION_STATUSES)
    assert isinstance(raw, str)
    return raw


def validate_lab_status(raw: object) -> str | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and raw in LAB_EQUILIBRATION_STATUSES)
    assert isinstance(raw, str)
    return raw


def validate_lab_warnings(raw: object) -> list[str]:
    _require(
        isinstance(raw, list)
        and len(raw) <= 32
        and all(isinstance(w, str) and LAB_WARNING_RE.fullmatch(w) for w in raw)
    )
    assert isinstance(raw, list)
    return list(raw)


def validate_collapse_reason(raw: object) -> str | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and 1 <= len(raw) <= 256 and raw.isprintable())
    assert isinstance(raw, str)
    return raw


def _extract_condition_collapse_reasons(cond: object) -> dict[str, str | None]:
    _require(isinstance(cond, dict))
    assert isinstance(cond, dict)
    metrics_raw = cond.get("metrics")
    if metrics_raw is None:
        return {}
    _require(isinstance(metrics_raw, dict))
    assert isinstance(metrics_raw, dict)
    out: dict[str, str | None] = {}
    for metric_name, entry in metrics_raw.items():
        _require(isinstance(metric_name, str) and bool(METRIC_RE.fullmatch(metric_name)))
        _require(isinstance(entry, dict))
        out[metric_name] = validate_collapse_reason(entry.get("collapse_reason"))
    return out


def extract_lab_collapse_reasons(
    study_json: dict[str, Any], cond_indices: list[int]
) -> dict[int, dict[str, str | None]]:
    out: dict[int, dict[str, str | None]] = {idx: {} for idx in cond_indices}
    raw_conds = study_json.get("conditions")
    if raw_conds is None:
        return out
    _require(isinstance(raw_conds, list))
    assert isinstance(raw_conds, list)
    for idx in cond_indices:
        if 0 <= idx < len(raw_conds):
            out[idx] = _extract_condition_collapse_reasons(raw_conds[idx])
    return out


def _extract_example_frame_meta(cond: dict[str, Any]) -> tuple[int | None, int | None]:
    trials = cond.get("trials")
    seed = (
        trials[0].get("seed") if isinstance(trials, list) and trials and isinstance(trials[0], dict) else None
    )
    ex = cond.get("example")
    ex_map = ex.get("map") if isinstance(ex, dict) else None
    step = ex_map.get("step") if isinstance(ex_map, dict) else None
    return (_nonneg_int(seed) if seed is not None else None, _nonneg_int(step) if step is not None else None)


def validate_lab_example_outlier(
    raw: object, *, example_seed: int | None = None, example_step: int | None = None
) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(
        isinstance(raw, dict) and {"checked_metrics", "threshold", "is_outlier", "per_metric_z"}.issubset(raw)
    )
    assert isinstance(raw, dict)
    checked_metrics = _nonneg_int(raw["checked_metrics"])
    threshold, is_outlier = raw["threshold"], raw["is_outlier"]
    max_z, worst, pmz_raw = raw.get("max_abs_z"), raw.get("worst_metric"), raw["per_metric_z"]
    _require(_numeric(threshold) and threshold > 0 and type(is_outlier) is bool)
    _require(max_z is None or _numeric(max_z))
    if worst is not None:
        _require(isinstance(worst, str) and bool(METRIC_RE.fullmatch(worst)))
        worst = LAB_WORST_METRIC_ALIASES.get(worst, worst)
    _require(isinstance(pmz_raw, dict))
    assert isinstance(pmz_raw, dict)
    per_metric_z: dict[str, float | None] = {}
    for k, v in pmz_raw.items():
        _require(isinstance(k, str) and bool(METRIC_RE.fullmatch(k)) and (v is None or _numeric(v)))
        per_metric_z[k] = float(v) if v is not None else None
    return dict(
        checked_metrics=checked_metrics,
        max_abs_z=float(max_z) if max_z is not None else None,
        worst_metric=worst,
        threshold=float(threshold),
        is_outlier=is_outlier,
        per_metric_z=per_metric_z,
        example_seed=example_seed,
        example_step=example_step,
    )


def extract_lab_example_outliers(
    study_json: dict[str, Any], cond_indices: list[int]
) -> dict[int, dict[str, Any] | None]:
    out: dict[int, dict[str, Any] | None] = {idx: None for idx in cond_indices}
    raw_conds = study_json.get("conditions")
    if raw_conds is None:
        return out
    _require(isinstance(raw_conds, list))
    assert isinstance(raw_conds, list)
    for idx in cond_indices:
        if 0 <= idx < len(raw_conds):
            cond = raw_conds[idx]
            _require(isinstance(cond, dict))
            assert isinstance(cond, dict)
            ex_seed, ex_step = _extract_example_frame_meta(cond)
            out[idx] = validate_lab_example_outlier(
                cond.get("example_outlier"), example_seed=ex_seed, example_step=ex_step
            )
    return out


def modes_match_outlier_example(
    rows: list[dict[str, int | float]], outliers: dict[int, dict[str, Any] | None]
) -> bool:
    return any(
        (o := outliers.get(int(row["condition"]))) is not None
        and o["is_outlier"] is True
        and row["seed"] == o["example_seed"]
        and row["step"] == o["example_step"]
        for row in rows
    )


def parse_lab_summary_row(row: dict[str, Any], collapse_reason: str | None = None) -> dict[str, Any]:
    return dict(
        mean=parse_optional_float(row["mean"]),
        sem=parse_optional_float(row["sem"]),
        paired_delta_vs_0=parse_optional_float(row["paired_delta_vs_0"]),
        paired_sem=parse_optional_float(row["paired_sem"]),
        baseline_condition=parse_optional_int(row.get("baseline_condition")),
        valid_seeds=parse_optional_int(row.get("valid_seeds")),
        total_seeds=parse_optional_int(row.get("total_seeds")),
        valid_frames=parse_optional_int(row.get("valid_frames")),
        total_frames=parse_optional_int(row.get("total_frames")),
        paired_ci95_low=parse_optional_float(row.get("paired_ci95_low")),
        paired_ci95_high=parse_optional_float(row.get("paired_ci95_high")),
        sign_test_p=parse_optional_prob(row.get("sign_test_p")),
        holm_p=parse_optional_prob(row.get("holm_p")),
        equilibrated=parse_optional_bool(row.get("equilibrated")),
        equilibration_status=parse_optional_lab_status(row.get("equilibration_status")),
        equilibration_warnings=parse_optional_lab_warnings(row.get("equilibration_warnings")),
        collapse_reason=collapse_reason,
    )


def _study_condition_equilibration(study_json: dict[str, Any], idx: int) -> dict[str, Any] | None:
    raw_conds = study_json.get("conditions")
    if not isinstance(raw_conds, list) or idx < 0 or idx >= len(raw_conds):
        return None
    cond = raw_conds[idx]
    if not isinstance(cond, dict):
        return None
    eq = cond.get("equilibration")
    return eq if isinstance(eq, dict) else None


def lab_status_from_study(study_json: dict[str, Any], idx: int) -> str | None:
    eq = _study_condition_equilibration(study_json, idx)
    if eq is None or "status" not in eq:
        return None
    return validate_lab_status(eq["status"])


def _drift_seeds_for_observable(obs: object, out: set[int]) -> None:
    if not isinstance(obs, dict) or not isinstance(obs.get("seeds"), list):
        return
    for entry in obs["seeds"]:
        if isinstance(entry, dict) and entry.get("drift_significant") is True:
            seed = entry.get("seed")
            if type(seed) is int and seed >= 0:
                out.add(seed)


def lab_drift_seeds_from_study(study_json: dict[str, Any], cond_indices: list[int]) -> list[int]:
    drift_seeds: set[int] = set()
    for idx in cond_indices:
        eq = _study_condition_equilibration(study_json, idx)
        if eq is None:
            continue
        for obs_key in LAB_OBSERVABLE_KEYS:
            _drift_seeds_for_observable(eq.get(obs_key), drift_seeds)
    return sorted(drift_seeds)


def _collect_observable_drift(obs: object, drift_seeds: set[int]) -> tuple[bool, bool]:
    if not isinstance(obs, dict):
        return False, False
    has_data = False
    any_drift = False
    obs_flag = obs.get("any_drift_significant")
    _require(obs_flag is None or type(obs_flag) is bool)
    if type(obs_flag) is bool:
        has_data = True
        any_drift = obs_flag
    seeds = obs.get("seeds")
    if isinstance(seeds, list):
        for entry in seeds:
            if not isinstance(entry, dict) or "drift_significant" not in entry:
                continue
            flag = entry["drift_significant"]
            _require(type(flag) is bool)
            has_data = True
            if flag:
                any_drift = True
                seed = entry.get("seed")
                if type(seed) is int and seed >= 0:
                    drift_seeds.add(seed)
    return has_data, any_drift


def lab_condition_caveats(study_json: dict[str, Any], idx: int) -> dict[str, Any] | None:
    eq = _study_condition_equilibration(study_json, idx)
    if eq is None:
        return None
    drift_seeds: set[int] = set()
    has_data = False
    any_drift = False
    for obs_key in LAB_OBSERVABLE_KEYS:
        obs_has_data, obs_any_drift = _collect_observable_drift(eq.get(obs_key), drift_seeds)
        has_data = has_data or obs_has_data
        any_drift = any_drift or obs_any_drift
    if not has_data:
        return None
    return dict(
        any_drift_significant=any_drift,
        runs_with_drift=len(drift_seeds),
    )


def _resolve_condition_caveat(
    idx: int,
    cmeta: dict[str, Any],
    study_json: dict[str, Any],
) -> tuple[bool | None, str | None, list[str] | None, bool | None]:
    eq = cmeta.get("equilibrated")
    warns = cmeta.get("equilibration_warnings")
    status = cmeta.get("equilibration_status")
    if status is None:
        status = lab_status_from_study(study_json, idx)
    eq_flag = eq if eq is not None else (status == "equilibrated" if status is not None else None)
    return eq, status, warns, eq_flag


def aggregate_lab_caveats(
    cond_indices: list[int],
    meta_by_cond: dict[int, dict[str, Any]],
    study_json: dict[str, Any],
) -> dict[str, Any]:
    unequilibrated: list[int] = []
    inconclusive: list[int] = []
    not_equilibrated: list[int] = []
    warnings_set: set[str] = set()
    flagged: list[dict[str, Any]] = []
    eq_flags: list[bool] = []
    for idx in sorted(set(cond_indices)):
        eq, status, warns, eq_flag = _resolve_condition_caveat(idx, meta_by_cond.get(idx, {}), study_json)
        if eq_flag is not None:
            eq_flags.append(eq_flag)
            if not eq_flag:
                unequilibrated.append(idx)
        if status == "inconclusive":
            inconclusive.append(idx)
        elif status == "not_equilibrated":
            not_equilibrated.append(idx)
        if warns:
            warnings_set.update(warns)
        if eq is False or status in ("inconclusive", "not_equilibrated") or warns:
            flagged.append(
                dict(
                    condition_index=idx,
                    equilibrated=eq,
                    equilibration_status=status,
                    warnings=list(warns or []),
                )
            )
    drift_seeds = lab_drift_seeds_from_study(study_json, cond_indices)
    all_eq = all(eq_flags) if eq_flags else None
    return dict(
        has_caveats=bool(flagged or drift_seeds),
        all_equilibrated=all_eq,
        unequilibrated_conditions=unequilibrated,
        inconclusive_conditions=inconclusive,
        not_equilibrated_conditions=not_equilibrated,
        equilibration_warnings=sorted(warnings_set),
        drift_significant_seeds=drift_seeds,
        flagged_conditions=flagged,
    )


def project_lab_seed_equilibration(raw: object) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    assert isinstance(raw, dict)
    drift_err = raw.get("drift_err")
    _require(drift_err is None or _numeric(drift_err))
    _require(_numeric(raw["drift"]) and type(raw["drift_significant"]) is bool)
    _require(_numeric(raw["g"]) and _numeric(raw["n_eff"]))
    return dict(
        seed=_nonneg_int(raw["seed"]),
        n=_nonneg_int(raw["n"]),
        drift=raw["drift"],
        drift_err=drift_err,
        drift_significant=raw["drift_significant"],
        g=raw["g"],
        n_eff=raw["n_eff"],
    )


def project_lab_observable_summary(obs: object) -> dict[str, Any] | None:
    if obs is None:
        return None
    _require(isinstance(obs, dict))
    assert isinstance(obs, dict)
    summary: dict[str, Any] = {}
    for field in LAB_OBSERVABLE_SUMMARY_FLOAT_FIELDS:
        val = obs.get(field)
        _require(val is None or _numeric(val))
        summary[field] = val
    any_drift = obs.get("any_drift_significant")
    _require(any_drift is None or type(any_drift) is bool)
    summary["any_drift_significant"] = any_drift
    summary["warnings"] = validate_lab_warnings(obs.get("warnings", []))
    return summary


def _project_lab_condition_equilibration(eq_raw: dict[str, Any], seed: int) -> dict[str, Any]:
    _require(type(eq_raw["equilibrated"]) is bool)
    status = validate_lab_status(eq_raw.get("status"))
    warns = validate_lab_warnings(eq_raw.get("warnings", []))
    per_obs: dict[str, Any] = {}
    obs_summaries: dict[str, Any] = {}
    for obs_key in LAB_OBSERVABLE_KEYS:
        obs = eq_raw.get(obs_key)
        obs_summaries[obs_key] = project_lab_observable_summary(obs)
        if isinstance(obs, dict) and isinstance(obs.get("seeds"), list):
            match = next((e for e in obs["seeds"] if isinstance(e, dict) and e.get("seed") == seed), None)
            per_obs[obs_key] = project_lab_seed_equilibration(match)
        else:
            per_obs[obs_key] = None
    return dict(
        samples_per_seed=_nonneg_int(eq_raw["samples_per_seed"]),
        status=status,
        equilibrated=eq_raw["equilibrated"],
        warnings=warns,
        observable_summaries=obs_summaries,
        **per_obs,
    )


def _project_lab_trial_frames(trials: object, seed: int) -> dict[str, Any] | None:
    if not isinstance(trials, list):
        return None
    trial = next((t for t in trials if isinstance(t, dict) and t.get("seed") == seed), None)
    if trial is None:
        return None
    vf_raw = trial.get("valid_frames", {})
    _require(isinstance(vf_raw, dict))
    assert isinstance(vf_raw, dict)
    valid_frames = {
        _short_str(k, 128): _nonneg_int(v)
        for k, v in vf_raw.items()
        if isinstance(k, str) and METRIC_RE.fullmatch(k)
    }
    return dict(
        total_frames=_nonneg_int(trial["total_frames"]),
        valid_frames=valid_frames,
    )


def extract_lab_study_seed_info(
    study_json: dict[str, Any],
    cond_idx: int,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    raw_conds = study_json.get("conditions")
    if not isinstance(raw_conds, list) or cond_idx >= len(raw_conds):
        return None, None
    cond = raw_conds[cond_idx]
    _require(isinstance(cond, dict))
    assert isinstance(cond, dict)
    eq_raw = cond.get("equilibration")
    eq_out = _project_lab_condition_equilibration(eq_raw, seed) if isinstance(eq_raw, dict) else None
    frames_out = _project_lab_trial_frames(cond.get("trials"), seed)
    return eq_out, frames_out


def collapse_seed_means(per_seed: dict[int, list[float | None]]) -> dict[int, float | None]:
    lengths = {len(vals) for vals in per_seed.values()}
    _require(len(lengths) == 1 and next(iter(lengths)) > 0)
    means: dict[int, float | None] = {}
    for seed, vals in per_seed.items():
        valid = [v for v in vals if v is not None]
        means[seed] = statistics.mean(valid) if len(valid) == len(vals) else None
    return means


def lab_pair_caveats(
    base_cav: dict[str, Any],
    pairs: list[dict[str, Any]],
    baseline: int,
    cidx: int,
    metric: str,
    collapse_reasons: dict[int, dict[str, str | None]],
) -> dict[str, Any]:
    excluded = [row["seed"] for row in pairs if row["delta"] is None]
    b_reason = collapse_reasons.get(baseline, {}).get(metric)
    c_reason = collapse_reasons.get(cidx, {}).get(metric)
    if b_reason and c_reason and b_reason != c_reason:
        reason: str | None = f"condition {baseline}: {b_reason}; condition {cidx}: {c_reason}"
    else:
        reason = c_reason or b_reason
    return dict(
        base_cav,
        has_caveats=bool(base_cav["has_caveats"] or excluded or reason),
        excluded_seeds=excluded,
        collapse_reason=reason,
    )


def merge_lab_batch_caveats(overall_caveats: dict[str, Any], pending: list[dict[str, Any]]) -> dict[str, Any]:
    excluded: set[int] = set()
    reasons: set[str] = set()
    for item in pending:
        cav = item["caveats"]
        excluded.update(cav.get("excluded_seeds", ()))
        reason = cav.get("collapse_reason")
        if reason is not None:
            reasons.add(reason)
    return dict(
        overall_caveats,
        has_caveats=bool(overall_caveats["has_caveats"] or excluded or reasons),
        excluded_seeds=sorted(excluded),
        collapse_reasons=sorted(reasons),
    )
