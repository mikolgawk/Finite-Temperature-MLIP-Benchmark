"""Minimal ASE loader for the silver integration example."""

from ase.calculators.emt import EMT


class DemoEMT(EMT):
    """Expose the two properties requested by the custom MD runner.

    EMT can compute stress internally. This demo checks the interface only.
    For production timings disable stress computation in the model itself.
    """

    implemented_properties = ["energy", "forces"]


def make_calculator(*, compute_stress=False):
    """Use the same potential for MD and pressure on saved frames."""
    return EMT() if compute_stress else DemoEMT()
