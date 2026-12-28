"""Eager ASE loaders matching the V2 ORB calculators."""

_MODELS = {
    "orb-v2": ("orb_v2", "float32-highest"),
    "orb-v3-direct-omat": ("orb_v3_direct_20_omat", "float32-high"),
    "orb-v3-omat": ("orb_v3_conservative_inf_omat", "float32-highest"),
}


def make_calculator(*, preset, device="cpu", compute_stress=False):
    if preset not in _MODELS:
        raise ValueError(f"Unknown ORB preset {preset!r}")

    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    name, precision = _MODELS[preset]
    model, adapter = getattr(pretrained, name)(device=device, precision=precision, compile=False)
    if not compute_stress:
        model.disable_stress()
    calculator = ORBCalculator(model, atoms_adapter=adapter, device=device)
    # The conservative model needs grad_forces to map its predictions to ASE forces.
    if preset == "orb-v3-direct-omat" and not compute_stress:
        calculator.implemented_properties = ["energy", "free_energy", "forces"]
    return calculator
