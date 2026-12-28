"""Eager ASE MatterSim v1 models and local MatterSim checkpoints."""

from pathlib import Path


_MODELS = {
    "mattersim-v1-1m": "MatterSim-v1.0.0-1M.pth",
    "mattersim-v1-5m": "MatterSim-v1.0.0-5M.pth",
}


def make_calculator(*, preset, device="cpu", compute_stress=False, checkpoint=None):
    if preset == "mattersim":
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError("Use --model mattersim --checkpoint PATH with an existing MatterSim file")
        # Bare filenames matching a built-in model trigger a download in MatterSim.
        load_path = str(Path(checkpoint).resolve())
    elif preset in _MODELS:
        if checkpoint is not None:
            raise ValueError("Use --model mattersim --checkpoint PATH for local MatterSim weights")
        load_path = _MODELS[preset]
    else:
        raise ValueError(f"Unknown MatterSim preset {preset!r}")

    from mattersim.forcefield import MatterSimCalculator

    calculator = MatterSimCalculator(load_path=load_path, device=device, compute_stress=compute_stress,
                                     dtype="float32", compile=False)
    if not compute_stress:
        calculator.implemented_properties = ["energy", "free_energy", "forces"]
    return calculator
