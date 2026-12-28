"""CHGNet 0.3.0 or a local checkpoint saved by CHGNet's trainer."""


def make_calculator(*, preset, device="cpu", compute_stress=False, checkpoint=None):
    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet

    class ForceOnlyCalculator(CHGNetCalculator):
        implemented_properties = ("energy", "free_energy", "forces")

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms=atoms, properties=properties, system_changes=system_changes, task="ef")

    model = (CHGNet.load(model_name="0.3.0", use_device=device) if checkpoint is None
             else CHGNet.from_file(str(checkpoint)))
    calculator = CHGNetCalculator if compute_stress else ForceOnlyCalculator
    return calculator(model=model, use_device=device, on_isolated_atoms="error")
