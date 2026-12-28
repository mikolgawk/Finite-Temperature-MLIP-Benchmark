"""Single-system V2 evaluations for the custom-model CLI.

Callbacks receive ASE Atoms. Energies are totals in eV, forces are in eV/Å,
and stress is the potential part of the ASE stress in eV/Å³.
"""

from __future__ import annotations

import csv
from math import isfinite, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from .observables import _prefix

CONFIG = Path(__file__).resolve().parents[1] / "paper_v2_configs"


def _reference_frames(path: Path, metadata: dict):
    """Read only the selected prefix, including the curated CuZrAl trajectory."""
    from ase.io import iread

    limit = _prefix(metadata)
    count = 0
    for atoms in iread(path, index=":" if limit is None else f":{limit}"):
        if not len(atoms):
            raise ValueError(f"Empty reference frame {count} in {path}")
        count += 1
        yield atoms
    if not count or (limit is not None and count != limit):
        raise ValueError(f"Expected {limit or 'at least one'} reference frames in {path}, found {count}")


def _offsets(ref_path: Path, system: str, predict: Callable):
    """Evaluate the paper's isolated-atom offsets with the same checkpoint."""
    from ase.io import read
    from paper_v2_configs.e_f_rmses.rmse_ase_scripts.ase_rmse import correction_files

    settings = SimpleNamespace(
        ref_dir=ref_path.parent.parent,
        isolated_atom_dir=CONFIG / "data/Hydrogen_E0",
        raw_energies=False,
    )
    offsets = {}
    for symbol, path in correction_files(system.split("_")[0], settings).items():
        try:
            atom = read(path)
            ref = atom.info["REF_energy"] if "REF_energy" in atom.info else atom.get_potential_energy()
            predicted, _ = predict(atom.copy())
            offset = float(predicted) - float(ref)
            if not isfinite(offset):
                raise ValueError("non-finite isolated-atom energy")
            offsets[symbol] = offset
        except Exception as exc:
            raise ValueError(f"Isolated-atom correction failed for {path}: {exc}") from exc
    return offsets


def _save(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def evaluate_rmse(ref_path: Path, metadata: dict, system: str, predict: Callable, out: Path,
                  *, progress: Callable | None = None) -> dict:
    """Compare total energy per atom and all Cartesian force components on AIMD frames."""
    import numpy as np
    from paper_v2_configs.e_f_rmses.rmse_ase_scripts.ase_rmse import reference

    offsets = _offsets(ref_path, system, predict)
    energy_sq = force_sq = 0.0
    components = 0
    rows = []
    count = _prefix(metadata)
    for index, atoms in enumerate(_reference_frames(ref_path, metadata)):
        try:
            true_e, true_f = reference(atoms)
            model_e, model_f = predict(atoms.copy())
            model_e = float(model_e)
            model_f = np.asarray(model_f, dtype=float)
            for label, energy, forces in (("reference", true_e, true_f), ("model", model_e, model_f)):
                if forces.shape != (len(atoms), 3):
                    raise ValueError(f"Invalid {label} force shape {forces.shape}")
                if not isfinite(energy) or not np.isfinite(forces).all():
                    raise ValueError(f"Non-finite {label} energy or forces")

            offset = sum(offsets.get(s, 0.0) for s in atoms.get_chemical_symbols())
            delta = (model_e - true_e - offset) / len(atoms)
            squared = float(np.sum((model_f - true_f) ** 2))
            energy_sq += delta ** 2
            force_sq += squared
            components += true_f.size
            if not isfinite(energy_sq) or not isfinite(force_sq):
                raise ValueError("Non-finite squared error")
            rows.append(dict(frame_index=index, natoms=len(atoms), reference_energy_ev=true_e,
                             model_energy_ev=model_e, isolated_offset_ev=offset,
                             energy_error_ev_atom=delta, force_rmse_ev_angstrom=sqrt(squared / true_f.size)))
        except Exception as exc:
            raise ValueError(f"{system} RMSE frame {index}: {exc}") from exc
        if progress is not None:
            progress(index + 1, count)
    _save(out / "rmse_frames.csv", rows)
    return {"energy_rmse_ev_atom": sqrt(energy_sq / len(rows)),
            "force_rmse_ev_angstrom": sqrt(force_sq / components)}


def _pressure_times(rows, label):
    if not rows:
        raise ValueError(f"No {label} pressure frames")
    previous = float("-inf")
    for row in rows:
        t = row["time_fs"]
        if not isfinite(t) or t <= previous:
            raise ValueError(f"{label} frame times must be finite and strictly increasing")
        previous = t
    return rows[0]["time_fs"], rows[-1]["time_fs"]


def evaluate_pressure(ref_path: Path, trajectory: Path, metadata: dict, system: str,
                      stress: Callable, out: Path, *, progress: Callable | None = None) -> dict:
    """Compare pressure histograms and means within the common simulation-time window."""
    import h5py
    import numpy as np
    from paper_v2_configs.pressures.get_model_pressure_errors import pressure_histogram_similarity
    from paper_v2_configs.pressures.pressure_evaluator import _frames, _pressure_row

    if metadata.get("stress_print_stride", 1) is None:
        raise ValueError(f"{system} has no reference stress")
    dt = float(metadata["timestep"])
    stride = int(metadata.get("position_print_stride") or 1)
    if not isfinite(dt) or dt <= 0 or stride < 1:
        raise ValueError(f"{system} requires a positive timestep and position stride")

    ref = []
    for i, atoms in enumerate(_reference_frames(ref_path, metadata)):
        if i == 0:
            numbers = atoms.get_atomic_numbers()
        try:
            tensor = (atoms.info["REF_stress"] if "REF_stress" in atoms.info
                      else atoms.get_stress(voigt=False, include_ideal_gas=False))
            step = float(atoms.info.get("step", i * stride))
            time_fs = float(atoms.info.get("time_fs", step * dt))
            ref.append(dict(frame_index=i, step=step, time_fs=time_fs, **_pressure_row(tensor, system)))
        except Exception as exc:
            raise ValueError(f"{system} reference stress frame {i}: {exc}") from exc
    ref_start, ref_end = _pressure_times(ref, "reference")

    # Explicit step numbers take precedence over the HDF5 first_step/stride fallback.
    with h5py.File(trajectory, "r") as handle:
        count = len(handle["data/positions"])
        first = 0 if "steps/positions" in handle else float(handle.attrs.get("first_step", 0))
        meta = dict(metadata, timestep=float(handle.attrs.get("timestep_fs", dt)),
                    position_print_stride=int(handle.attrs.get("record_interval", stride)))
    if not isfinite(meta["timestep"]) or meta["timestep"] <= 0 or meta["position_print_stride"] < 1:
        raise ValueError(f"{system} requires a positive model timestep and record interval")
    model = []
    for i, step, _, atoms in _frames(trajectory, meta, None):
        if i == 0 and not np.array_equal(numbers, atoms.numbers):
            raise ValueError(f"{system} reference and model atomic identities or order differ")
        # Keep model-specific exceptions distinguishable from malformed tensor data.
        tensor = stress(atoms)
        try:
            step += first
            model.append(dict(frame_index=i, step=step, time_fs=step * meta["timestep"],
                              **_pressure_row(tensor, system)))
        except Exception as exc:
            raise ValueError(f"{system} model stress frame {i}: {exc}") from exc
        if progress is not None:
            progress(i + 1, count)
    model_start, model_end = _pressure_times(model, "model")
    start, end = max(ref_start, model_start), min(ref_end, model_end)
    if end < start:
        raise ValueError(f"{system} reference and model have no overlapping simulation time")

    def matched(rows):
        return [r for r in rows if start - 1e-8 <= r["time_fs"] <= end + 1e-8]

    ref, model = matched(ref), matched(model)
    reference_values = np.array([r["pressure_GPa"] for r in ref])
    model_values = np.array([r["pressure_GPa"] for r in model])
    score = pressure_histogram_similarity(reference_values, model_values, bins=80)
    if not score or not isfinite(score["pressure_error_percent"]):
        raise ValueError(f"{system} has no valid pressure histogram in the common time window")

    _save(out / "pressure_reference.csv", ref)
    _save(out / "pressure_model.csv", model)
    return {"pressure_error_pct": score["pressure_error_percent"],
            "pressure_mae_gpa": float(abs(reference_values.mean() - model_values.mean()))}
