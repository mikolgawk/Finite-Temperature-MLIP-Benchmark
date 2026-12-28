"""Checks shared by custom MD runs. All trajectory checks run outside timing."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path


class MDIntegrationError(RuntimeError):
    """The MD backend failed while integrating a prepared system."""


def md_settings(meta: Mapping, max_steps: int | None):
    """Reject invalid metadata before invoking a model or starting timed MD."""
    temperature = float(meta["temperature"])
    dt = float(meta["timestep"])
    tau = float(meta["thermostat_coupling_constant"])
    stride = int(meta.get("position_print_stride", 1))
    if not all(0 < x < math.inf for x in (temperature, dt, tau, stride)):
        raise ValueError("MD temperature, timestep, coupling time and stride must be positive")
    full_steps = round(float(meta["trajectory_length_ps"]) * 1000.0 / dt)
    n_steps = min(full_steps, max_steps) if max_steps is not None else full_steps
    if n_steps < 1:
        raise ValueError("MD requires at least one step")
    return temperature, dt, tau, stride, full_steps, n_steps


def run_integration(integrate: Callable, /, *args, **kwargs):
    """Keep setup, resource errors and output processing out of MD penalties."""
    try:
        return integrate(*args, **kwargs)
    except (OSError, MemoryError):
        raise
    except Exception as exc:
        # torch.OutOfMemoryError derives from RuntimeError, not MemoryError.
        if type(exc).__name__ == "OutOfMemoryError":
            raise
        raise MDIntegrationError(f"{type(exc).__name__}: {exc}") from exc


class UnstableTrajectory(ValueError):
    """A saved state is non-finite or shows severe, persistent overheating."""


def audit_trajectory(
    path: Path,
    n_steps: int,
    stride: int,
    temperature_k: float,
    *,
    fixed: Sequence[int] = (),
) -> None:
    """Validate saved states and record temperature diagnostics in the HDF5 file.

    The paper's failed_md_runs.md describes a manual audit. For new models
    conservatively flag >10 times target in at least half the saved frames,
    including the last one. Retain transient spikes and moderate heating.
    """
    import h5py
    import numpy as np
    from ase import units

    if n_steps < 1 or stride < 1 or not math.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Expected positive step count, stride and target temperature")
    n_frames = n_steps // stride + 1  # Both reporters include step zero.
    with h5py.File(path, "r+") as handle:
        data = handle["data"]
        masses = np.asarray(data["masses"], dtype=float).reshape(-1)
        n_atoms = len(masses)
        if not n_atoms or not np.isfinite(masses).all() or (masses <= 0).any():
            raise ValueError("Invalid trajectory masses")
        if data["atomic_numbers"].size != n_atoms:
            raise ValueError("Mismatch between atomic numbers and masses")
        for key, shape in (
            ("positions", (n_frames, n_atoms, 3)),
            ("velocities", (n_frames, n_atoms, 3)),
            ("cell", (n_frames, 3, 3)),
        ):
            if data[key].shape != shape:
                raise ValueError(f"Expected {key} shape {shape}, got {data[key].shape}")
        for key in ("temperature", "kinetic_energy", "potential_energy"):
            if key in data and not np.isfinite(data[key][:]).all():
                raise UnstableTrajectory(f"Non-finite logged {key}")

        # TorchSim stores native velocities (sqrt(eV/u)). The ASE writer
        # converts to Angstrom/ps. Undo only that conversion before computing T.
        engine = handle.attrs["engine"]
        if engine not in ("ase", "torchsim"):
            raise ValueError(f"Unrecognized trajectory engine {engine!r}")
        velocity_scale = 1000 * units.fs if engine == "ase" else 1.0
        fixed = list(fixed)
        # The pinned Pt layer fixes the laboratory frame. Else follow the
        # paper's 3(N-1) convention, with three DOF for a single atom.
        dof = 3 * (n_atoms - len(fixed) if fixed else max(1, n_atoms - 1))
        if dof <= 0:
            raise ValueError("No mobile atoms")
        if fixed:
            pinned = data["positions"][0][fixed]
        peak = 0.0
        hot_frames = 0
        limit = 10.0 * temperature_k
        for start in range(0, n_frames, 256):
            frames = slice(start, start + 256)
            x = data["positions"][frames]
            v = data["velocities"][frames].astype(float) / velocity_scale
            for key, values in (
                ("positions", x), ("velocities", v), ("cell", data["cell"][frames])
            ):
                if not np.isfinite(values).all():
                    raise UnstableTrajectory(f"Non-finite {key} in trajectory")
            if fixed and ((x[:, fixed] != pinned).any() or v[:, fixed].any()):
                raise UnstableTrajectory("Fixed atoms moved during MD")
            temperatures = np.einsum("i,fij,fij->f", masses, v, v) / (dof * units.kB)
            if not np.isfinite(temperatures).all():
                raise UnstableTrajectory("Non-finite kinetic temperature")
            peak = max(peak, float(temperatures.max()))
            hot_frames += int(np.count_nonzero(temperatures > limit))

        handle.attrs.update(peak_temperature_K=peak, frames_over_10x_target=hot_frames)
        if hot_frames * 2 >= n_frames and temperatures[-1] > limit:
            raise UnstableTrajectory(
                f"Temperature above 10x target in {hot_frames}/{n_frames} frames "
                f"including the last frame (peak {peak:g} K)"
            )
