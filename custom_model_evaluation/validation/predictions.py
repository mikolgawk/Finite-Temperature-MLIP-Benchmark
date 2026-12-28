"""Fixed-coordinate CHGNet predictions, independent of trajectory divergence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..model_adapter import Adapter
from .legacy_md import NAME, SCRIPT


def predict_frames(reference: Path, device: str, path: str):
    """Use a fresh process for each path so model and import state are independent."""
    import torch
    from ase.io import read

    if path == "cli":
        adapter = Adapter(argparse.Namespace(
            name=NAME, backend="ase", accelerated=False, device=device,
            model=f"{SCRIPT}:build_calculator",
        ))
        calculator = adapter.model
        predict = adapter.predict
    elif path == "paper":
        from paper_v2_configs.md_eager.md_chgnet_force_only import build_calculator

        calculator = build_calculator(device)

        def predict(atoms):
            frame = atoms.copy()
            frame.calc = calculator
            return frame.get_potential_energy(), frame.get_forces()
    else:
        raise ValueError(path)
    weights = hashlib.sha256()
    for key, value in sorted(calculator.model.state_dict().items()):
        weights.update(key.encode())
        weights.update(value.detach().cpu().numpy().tobytes())

    results = []
    for i in (0, 709, 1417):
        frame = read(reference, index=i)
        energy, forces = predict(frame)
        if not np.isfinite(energy) or not np.isfinite(forces).all() or forces.shape != (150, 3):
            raise ValueError(f"Invalid CHGNet prediction at frame {i}")
        results.append(dict(frame=i, energy_eV=float(energy), forces_eV_A=forces.tolist()))
    return dict(path=path, device=device, torch_threads=torch.get_num_threads(),
                precision=torch.get_float32_matmul_precision(),
                checkpoint=calculator.model.version, state_sha256=weights.hexdigest(), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=("cli", "paper"))
    parser.add_argument("device")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = predict_frames(args.reference, args.device, args.path)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
