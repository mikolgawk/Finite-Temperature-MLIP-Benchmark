"""Eager ASE loaders for MACE foundation models and local checkpoints."""

from pathlib import Path


_MODELS = {
    "mace-mp-0": "medium",
    "mace-mpa-0": "medium-mpa-0",
    "mace-mh-omat": "mh-1",
}


def _force_only(module, args, kwargs):
    # MACE 0.3.16 requests stress even for ASE energy/force calls. Match V2 MD.
    kwargs.update(compute_stress=False, compute_virials=False, compute_displacement=False,
                  compute_atomic_stresses=False, compute_edge_forces=False)
    return args, kwargs


def make_calculator(*, preset, device="cpu", compute_stress=False, checkpoint=None, head=None):
    from mace.calculators import MACECalculator, mace_mp

    options = dict(device=device, default_dtype="float32")
    if preset == "mace":
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError("Use --model mace --checkpoint PATH with an existing MACE file")
        # A Path selects one literal file. A string would be interpreted as a glob.
        calculator = MACECalculator(model_paths=Path(checkpoint), head=head, **options)
    elif preset in _MODELS:
        if checkpoint is not None or head is not None:
            raise ValueError("Use --model mace --checkpoint PATH to supply custom MACE weights or a head")
        head = "omat_pbe" if preset == "mace-mh-omat" else None
        calculator = mace_mp(model=_MODELS[preset], head=head, **options)
    else:
        raise ValueError(f"Unknown MACE preset {preset!r}")

    # The underlying calculator silently substitutes the last head on a miss.
    if head is not None and calculator.head != head:
        raise ValueError(f"Unknown MACE head {head!r}. Available heads: {calculator.available_heads}")
    if not compute_stress:
        for model in calculator.models:
            model.register_forward_pre_hook(_force_only, with_kwargs=True)
        calculator.implemented_properties = ["energy", "free_energy", "forces"]
    return calculator
