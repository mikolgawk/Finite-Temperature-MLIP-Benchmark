"""Timing records for completed ASE and TorchSim runs."""

import csv
from pathlib import Path


def write_timing(
    path: Path,
    *,
    calculator: str,
    system: str,
    temperature_k: float,
    n_steps: int,
    timestep_fs: float,
    thermostat: str,
    tau_fs: float,
    stride: int,
    elapsed: float,
    engine: str,
    seed: int,
) -> None:
    """Keep the V2 column order and precision identical across the two engines."""
    row = {
        "calculator": calculator,
        "system": system,
        "temperature_K": temperature_k,
        "n_steps": n_steps,
        "time_step_fs": timestep_fs,
        "thermostat": thermostat,
        "tau_fs": tau_fs,
        "record_interval": stride,
        "elapsed_seconds": f"{elapsed:.6f}",
        "seconds_per_step": f"{elapsed / n_steps:.9f}",
        "engine": engine,
        "seed": seed,
    }
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
