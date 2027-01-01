"""Streaming CSV row parsers for curve windowing in research_mcp_pkg.query."""

from __future__ import annotations

import math
from collections.abc import Iterator

from research_mcp_pkg.io import LAB_MODES, _numeric, _require


def parse_lab_key_int(raw: str) -> int:
    _require(len(raw) <= 32 and raw.isascii() and raw.isdigit())
    return int(raw)


def parse_required_int(raw: str) -> int:
    _require(len(raw) <= 64 and raw.isascii() and raw.isdigit())
    return int(raw)


def parse_required_float(raw: str) -> float:
    _require(len(raw) <= 64)
    val = float(raw)
    _require(_numeric(val))
    return val


def step_time_stream(
    records: Iterator[list[str]],
    width: int,
    step_idx: int,
    time_idx: int,
    need_step: bool,
    need_time: bool,
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == width)
        step = parse_required_int(rec[step_idx]) if need_step else None
        time = parse_required_float(rec[time_idx]) if need_time else None
        yield rec, step, time, None


def sk_stream(
    records: Iterator[list[str]], width: int, k_idx: int, need_k: bool
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == width)
        k_val = parse_required_float(rec[k_idx]) if need_k else None
        yield rec, None, None, k_val


def lab_modes_stream(
    records: Iterator[list[str]],
    condition: int | None,
    seed: int | None,
    need_step: bool,
    need_k: bool,
    available_seeds: set[int] | None = None,
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == len(LAB_MODES))
        row_cond = parse_lab_key_int(rec[0])
        row_seed = parse_lab_key_int(rec[1])
        if condition is not None and row_cond != condition:
            continue
        if available_seeds is not None:
            available_seeds.add(row_seed)
        if seed is not None and row_seed != seed:
            continue
        step = parse_required_int(rec[2]) if need_step else None
        k_val = (
            math.hypot(
                parse_required_float(rec[6]),
                parse_required_float(rec[7]),
                parse_required_float(rec[8]),
            )
            if need_k
            else None
        )
        yield rec, step, None, k_val
