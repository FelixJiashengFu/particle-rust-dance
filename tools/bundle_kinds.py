"""Per-study-kind ``hive-study/2`` contract rules shared by ``bundle_contract``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from bundle_runs import require as _require

STUDY_KINDS = frozenset(
    {"research", "sweep", "lab", "zao", "energy", "deepmd", "umbrella", "landscape", "fluid"}
)
MD_STUDY_KINDS = frozenset({"research", "sweep", "lab"})
NON_MD_STUDY_KINDS = STUDY_KINDS - MD_STUDY_KINDS
ZERO_STEP_STUDY_KINDS = frozenset({"zao", "energy", "umbrella", "landscape"})

MAX_JSON = 1024 * 1024
MAX_RUN_JSON = 16 * MAX_JSON
# Files that cover a whole study, as MAX_STUDY_JSON_BYTES in crates/hive-analytics/src/sweep.rs.
MAX_STUDY_JSON = 512 * MAX_JSON
MAX_CSV = 64 * MAX_JSON
ANY_SIZE = 2**63 - 1

FileChecker = Callable[[str, int], None]

_FLUID_BACKENDS = frozenset({"cpu", "cpu-sparse", "cpu-direct", "gpu", "auto"})
_MD_BACKENDS = frozenset({"cpu", "gpu", "auto"})

REQUIRED_ARTIFACTS_BY_KIND: dict[str, tuple[tuple[str, str, int], ...]] = {
    "sweep": (
        ("sweep_summary", "sweep_summary.json", MAX_STUDY_JSON),
        ("sweep_table", "sweep_table.csv", MAX_STUDY_JSON),
    ),
    "lab": (
        ("study_json", "study.json", MAX_STUDY_JSON),
        ("summary_csv", "summary.csv", MAX_CSV),
        ("samples_csv", "samples.csv", MAX_CSV),
    ),
    "zao": (
        ("molecule_json", "molecule.json", MAX_JSON),
        ("energies_csv", "energies.csv", MAX_CSV),
        ("ensemble_sdf", "ensemble.sdf", MAX_CSV),
    ),
    "energy": (
        ("results_json", "results.json", MAX_STUDY_JSON),
        ("summary_csv", "summary.csv", MAX_CSV),
        ("conditions_csv", "conditions.csv", MAX_CSV),
        ("report_html", "index.html", MAX_STUDY_JSON),
    ),
    "deepmd": (
        ("metadata_json", "metadata.json", MAX_JSON),
        ("observables_csv", "observables.csv", MAX_CSV),
        ("trajectory_xyz", "cyclohexane.xyz", MAX_CSV),
    ),
    "umbrella": (
        ("profile_json", "profile.json", MAX_STUDY_JSON),
        ("profile_csv", "profile.csv", MAX_CSV),
        ("overlap_csv", "overlap.csv", MAX_CSV),
        ("report_html", "index.html", MAX_STUDY_JSON),
    ),
    "landscape": (
        ("landscape_json", "landscape.json", MAX_STUDY_JSON),
        ("paired_csv", "paired.csv", MAX_CSV),
        ("cells_csv", "cells.csv", MAX_CSV),
        ("marginals_csv", "marginals.csv", MAX_CSV),
        ("report_html", "index.html", MAX_STUDY_JSON),
    ),
    "fluid": (
        ("summary_json", "summary.json", MAX_STUDY_JSON),
        ("config_yml", "config.yml", MAX_JSON),
        ("report_html", "index.html", MAX_STUDY_JSON),
    ),
}

_BASE_REQUIRED_BY_KIND: dict[str, frozenset[str]] = {
    "sweep": frozenset({"sweep_summary.json", "sweep_table.csv"}),
    "lab": frozenset({"study.json", "summary.csv", "samples.csv", "sites.csv", "modes.csv", "index.html"}),
    "research": frozenset({"config.yml", "index.html"}),
    "zao": frozenset({"molecule.json", "energies.csv", "ensemble.sdf"}),
    "energy": frozenset({"results.json", "summary.csv", "conditions.csv", "index.html"}),
    "deepmd": frozenset({"metadata.json", "observables.csv", "cyclohexane.xyz"}),
    "umbrella": frozenset({"profile.json", "profile.csv", "overlap.csv", "index.html"}),
    "landscape": frozenset({"landscape.json", "paired.csv", "cells.csv", "marginals.csv", "index.html"}),
    "fluid": frozenset({"summary.json", "config.yml", "index.html"}),
}


def required_v2_files_for_kind(kind: str, manifest: dict[str, Any]) -> set[str]:
    """Return required relative file paths for a ``hive-study/2`` bundle."""
    if kind not in _BASE_REQUIRED_BY_KIND:
        raise ValueError(f"unsupported study_kind in hive-study/2 manifest: {kind!r}")
    required = {"manifest.json", "ro-crate-metadata.json"} | set(_BASE_REQUIRED_BY_KIND[kind])
    if kind == "fluid":
        seeds = manifest.get("seeds")
        if isinstance(seeds, list):
            for seed in seeds:
                if type(seed) is int and 0 <= seed < 2**64:
                    required.add(f"final_seed{seed}.xyz")
    artifacts = manifest.get("artifacts")
    if isinstance(artifacts, dict):
        for value in artifacts.values():
            if isinstance(value, str):
                required.add(value)
    return required


def validate_kind_steps(kind: str, steps: object) -> None:
    if kind in ZERO_STEP_STUDY_KINDS:
        _require(type(steps) is int and steps == 0, f"invalid steps for {kind} bundle")
    elif kind == "deepmd":
        _require(type(steps) is int and 0 <= steps < 2**64, "invalid steps for deepmd bundle")
    else:
        _require(type(steps) is int and 0 < steps < 2**64, "invalid steps in manifest")


def validate_kind_backend(kind: str, backend: object) -> None:
    if kind in ("zao", "energy", "umbrella", "landscape"):
        _require(backend == kind, f"invalid backend for {kind} bundle")
    elif kind == "deepmd":
        _require(backend in ("deepmd", "cpu"), "invalid backend for deepmd bundle")
    elif kind == "fluid":
        _require(backend in _FLUID_BACKENDS, "invalid backend for fluid bundle")
    else:
        _require(backend in _MD_BACKENDS, "invalid backend in manifest")


def _opt_unit_str(value: object, message: str) -> str | None:
    if value is None:
        return None
    _require(isinstance(value, str) and 1 <= len(value) <= 32, message)
    assert isinstance(value, str)
    return value


def validate_kind_units(raw: dict[str, Any], kind: str, meta: dict[str, Any]) -> None:
    units = raw.get("units")
    length_unit = raw.get("length_unit")
    energy_unit = raw.get("energy_unit")
    if kind == "zao":
        _require(units == "physical", "unexpected units for zao bundle")
        _require(length_unit == "angstrom", "invalid length_unit for zao bundle")
        _require(energy_unit == "kcal/mol", "invalid energy_unit for zao bundle")
        meta.update(units="physical", length_unit="angstrom", energy_unit="kcal/mol")
    elif kind == "deepmd":
        _require(units == "physical", "unexpected units for deepmd bundle")
        _require(length_unit == "angstrom", "invalid length_unit for deepmd bundle")
        _require(energy_unit == "eV", "invalid energy_unit for deepmd bundle")
        meta.update(units="physical", length_unit="angstrom", energy_unit="eV")
    elif kind in ("energy", "umbrella", "landscape", "fluid"):
        _require(units in ("physical", "reduced"), f"unexpected units for {kind} bundle")
        meta["units"] = units
        if units == "reduced":
            _require(length_unit is None, f"unexpected length_unit for {kind} bundle")
            _require(energy_unit is None, f"unexpected energy_unit for {kind} bundle")
        else:
            if kind == "umbrella":
                _require(length_unit in ("nm", "angstrom"), "invalid length_unit for umbrella bundle")
                _require(energy_unit in (None, "kBT"), "invalid energy_unit for umbrella bundle")
            else:
                _opt_unit_str(length_unit, f"invalid length_unit for {kind} bundle")
                _opt_unit_str(energy_unit, f"invalid energy_unit for {kind} bundle")
            if length_unit is not None:
                meta["length_unit"] = length_unit
            if energy_unit is not None:
                meta["energy_unit"] = energy_unit
    else:
        _require(units == "reduced", f"unexpected units for {kind} bundle")
        _require(length_unit is None, f"unexpected length_unit for {kind} bundle")
        _require(energy_unit is None, f"unexpected energy_unit for {kind} bundle")
        meta["units"] = "reduced"


def validate_fluid_artifacts(
    artifacts: dict[str, Any],
    seeds: list[int],
    check_file: FileChecker | None,
) -> None:
    is_state = artifacts.get("samples_csv") == "samples.csv"
    is_viscosity = (
        artifacts.get("viscosity_csv") == "viscosity.csv"
        and artifacts.get("displacement_csv") == "displacement.csv"
    )
    _require(is_state != is_viscosity, "fluid bundle must declare either state or viscosity CSV artifacts")
    if check_file is not None:
        if is_state:
            check_file("samples.csv", MAX_CSV)
        else:
            check_file("viscosity.csv", MAX_CSV)
            check_file("displacement.csv", MAX_CSV)
        for seed in seeds:
            check_file(f"final_seed{seed}.xyz", ANY_SIZE)


def _check_optional_artifacts(
    artifacts: dict[str, Any], keys: tuple[str, ...], limit: int, check_file: FileChecker
) -> None:
    for key in keys:
        if (fname := artifacts.get(key)) is not None:
            check_file(fname, limit)


def _check_sweep_files(conditions: list[dict[str, Any]], check_file: FileChecker) -> None:
    for cond in conditions:
        for fname in cond["run_files"] or ():
            check_file(fname, MAX_RUN_JSON)
        for fname in (*(cond["thermo_files"] or ()), *(cond["xyz_files"] or ())):
            check_file(fname, ANY_SIZE)


def _check_research_files(seeds: list[int], check_file: FileChecker) -> None:
    check_file("config.yml", MAX_JSON)
    for seed in seeds:
        for suffix in (".csv", "-order.csv", "-sk.csv"):
            check_file(f"seed-{seed}{suffix}", MAX_CSV)


def check_extra_kind_files(
    artifacts: dict[str, Any],
    kind: str,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    check_file: FileChecker,
) -> None:
    if kind == "sweep":
        _check_sweep_files(conditions, check_file)
    elif kind == "lab":
        _check_optional_artifacts(
            artifacts, ("thermo_trace_csv", "sites_csv", "modes_csv"), MAX_CSV, check_file
        )
    elif kind == "research":
        _check_research_files(seeds, check_file)
    elif kind == "zao":
        _check_optional_artifacts(artifacts, ("embedding_csv",), MAX_CSV, check_file)
    elif kind == "landscape":
        _check_optional_artifacts(artifacts, ("paired_metadata_json", "benchmark_json"), MAX_JSON, check_file)
