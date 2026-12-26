"""Per-system costs for the standard accuracy versus MD timing figures."""

from __future__ import annotations

import csv
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from statistics import mean

import pandas as pd

from md_success import registered_md_failure_reason, torchsim_md_succeeded
from metric_sources import cohort_timing_files, source_from_path
from paper_models import include_paper_model
from system_filters import include_pressure_system, include_system


COST_COLUMN = "mean_time_per_step_per_atom_us"
COST_LABEL = "Mean time per MD step per atom [µs]"


def _trajectory(timing_csv: Path) -> Path:
    return timing_csv.with_name(f"nvt_{timing_csv.stem.removeprefix('md_timing_')}.h5")


def atom_count(timing_csv: Path, row: dict | None = None) -> int:
    """Count all simulated atoms, including atoms held fixed in the Pt slab."""
    if row is None:
        with timing_csv.open(newline="") as stream:
            row = next(csv.DictReader(stream))
    for key in ("natoms", "n_atoms"):
        if row.get(key) not in (None, ""):
            value = float(row[key])
            if value <= 0 or not value.is_integer():
                raise ValueError(f"Invalid {key} in {timing_csv}: {row[key]}")
            return int(value)

    trajectory = _trajectory(timing_csv)
    if trajectory.is_file() and trajectory.stat().st_size:
        import h5py

        with h5py.File(trajectory, "r") as handle:
            if "data/atomic_numbers" in handle:
                shape = handle["data/atomic_numbers"].shape
                if len(shape) in (1, 2) and shape[-1] > 0:
                    return shape[-1]
            if "data/positions" in handle:
                shape = handle["data/positions"].shape
                if len(shape) == 3 and shape[-1] == 3 and shape[-2] > 0:
                    return shape[-2]

    # The reference and MD cells contain the same atoms. Only read the XYZ header.
    ref = timing_csv.absolute().parents[2] / "ref-trajs" / timing_csv.parent.name / "traj.extxyz"
    if ref.is_file():
        with ref.open() as stream:
            count = int(stream.readline())
        if count > 0:
            return count
    raise ValueError(
        f"Missing atom count for {timing_csv}. Provide natoms or n_atoms in the "
        f"timing CSV, atomic numbers or positions in {trajectory}, or {ref}."
    )


def mean_timings(
    timings_dir: Path,
    model_key: Callable[[str], str],
    include_molecular_crystals: bool = False,
    *,
    exclude_pt_water: bool = False,
) -> pd.DataFrame:
    """Average step time per atom across successful systems, weighting each once."""
    if not timings_dir.is_dir():
        raise FileNotFoundError(f"Timing directory does not exist: {timings_dir}")
    include = include_pressure_system if exclude_pt_water else include_system
    runs: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    for path in cohort_timing_files(timings_dir):
        system = path.parent.name
        model = model_key(path.stem.removeprefix("md_timing_"))
        if not include(system, include_molecular_crystals) or not include_paper_model(model, timings_dir):
            continue
        # Standard benchmark runs require both the trajectory and its completed
        # timing record. Also accept independent timing tables for custom sources.
        if source_from_path(path) is not None:
            if not torchsim_md_succeeded(_trajectory(path)):
                continue
        elif registered_md_failure_reason(path):
            continue
        try:
            with path.open(newline="") as stream:
                row, = csv.DictReader(stream)
            seconds = float(row["seconds_per_step"])
            steps = float(row.get("n_steps", 1))
        except (csv.Error, KeyError, TypeError, ValueError):
            continue  # Empty failure markers or malformed timings.
        if not isfinite(seconds) or seconds <= 0 or not steps.is_integer() or steps <= 0:
            continue

        # A valid run without a denominator must not silently change the cohort.
        count = atom_count(path, row)
        if counts.setdefault(system, count) != count:
            raise ValueError(f"Inconsistent atom counts for {system} in {timings_dir}")
        by_system = runs.setdefault(model, {})
        if system in by_system:
            raise ValueError(f"Duplicate completed timings for {model} on {system} in {timings_dir}")
        by_system[system] = seconds

    if not runs:
        raise ValueError(f"No valid md_timing_*.csv files found under {timings_dir}")
    return pd.DataFrame([
        {
            "model": model,
            "mean_time_per_step_ms": 1e3 * mean(values.values()),
            COST_COLUMN: mean(1e6 * seconds / counts[system] for system, seconds in values.items()),
            "n_timing_systems": len(values),
            "timing_systems": ";".join(sorted(values)),
        }
        for model, values in sorted(runs.items())
    ])
