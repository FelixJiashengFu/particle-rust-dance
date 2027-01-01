"""Project the example frame and its diagnostic alongside Lab results."""

from __future__ import annotations

from typing import Any

from research_mcp_lab import METRIC_RE, _nonneg_int, _numeric, _require

LAB_WORST_METRIC_ALIASES = {"angle_rms": "angle_rms_deg", "energy_per_site": "potential_per_site"}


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
