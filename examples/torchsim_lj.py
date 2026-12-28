"""TorchSim 0.6.1 loader for the generated 32-atom silver integration test."""

import torch
from torch_sim.models.lennard_jones import LennardJonesModel


def make_model(*, device="cpu", dtype=torch.float32, compute_stress=False):
    # Place the pair minimum near the demo's 2.89 Å nearest-neighbour distance.
    # These illustrative parameters have not been fitted to silver.
    return LennardJonesModel(
        sigma=2.57,
        epsilon=0.2,
        cutoff=3.6,
        device=torch.device(device),
        dtype=dtype,
        compute_forces=True,
        compute_stress=compute_stress,
    )
