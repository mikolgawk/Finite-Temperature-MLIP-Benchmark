"""Match the fixed Pt(111) layer, isotope masses and thermostat in v2 MD."""

from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms as ASEFixAtoms

PT_WATER = "Pt111w24H2O_380K_Heenen_VASP"


def initial_structure(meta):
    """v2 uses data/... relative to the config root. Accept legacy repo paths too."""
    path = Path(meta["initfile_path"])
    root = Path(__file__).resolve().parent
    if path.parts[:1] == ("paper_v2_configs",):
        root = root.parent
    return root / path


def apply_reference_settings(atoms, name, meta):
    """Set the reference masses in place and validate the slab before integration."""
    if name != PT_WATER:
        return []
    if not atoms.constraints or any(not isinstance(c, ASEFixAtoms) for c in atoms.constraints):
        raise ValueError("Expected the Pt/water ASE FixAtoms constraint")
    fixed = sorted({int(i) for c in atoms.constraints for i in c.get_indices()})
    z = atoms.positions[:, 2]
    pt = np.flatnonzero(atoms.numbers == 78)
    if (len(atoms) != 108 or len(pt) != 36 or len(fixed) != 12
            or set(fixed) != set(pt[np.argsort(z[pt])[:12]])):
        raise ValueError("Pt/water must freeze exactly the bottom 12 of 36 Pt atoms")
    masses = meta["masses_u"]
    atoms.set_masses([masses[s] for s in atoms.get_chemical_symbols()])
    return fixed


def initialize_md(atoms, name, meta, device, dtype, seed, integrator, init_kwargs):
    """Keep ordinary systems unchanged and restore constraints lost in atoms_to_state."""
    import torch_sim as ts

    fixed = apply_reference_settings(atoms, name, meta)
    state = ts.initialize_state(atoms, device, dtype)
    state.rng = seed
    if not fixed:
        if atoms.constraints:
            raise ValueError(f"{name} has unhandled ASE constraints")
        return state, integrator, init_kwargs

    import torch
    from torch_sim.constraints import FixAtoms
    from torch_sim.integrators.nvt import (
        NVTNoseHooverState, nvt_nose_hoover_init, nvt_nose_hoover_step,
    )
    from torch_sim.units import MetalUnits

    if integrator != ts.Integrator.nvt_nose_hoover or state.n_systems != 1:
        raise ValueError("The pinned Pt slab requires single-system Nose-Hoover MD")
    class SlabFixAtoms(FixAtoms):
        def select_sub_constraint(self, atom_idx, sys_idx):
            # The 0.5.2 HDF5 reporter builds a CPU index when splitting CUDA
            # states. Both arguments to torch.isin must be on the same device.
            return super().select_sub_constraint(atom_idx.to(self.atom_idx.device), sys_idx)

    state.constraints = [SlabFixAtoms(atom_idx=torch.tensor(fixed, device=state.device))]
    dof = 3 * (len(atoms) - len(fixed))

    class PinnedNVT(NVTNoseHooverState):
        def get_number_of_degrees_of_freedom(self):
            # Use the thermostat's mobile DOF for the HDF5 temperature too.
            return self.chain.degrees_of_freedom

    def init(state, model, *, kT, dt, **kwargs):
        if state.get_number_of_degrees_of_freedom().item() != dof:
            raise ValueError("Fixed Pt atoms lost during state conversion")
        # The slab pins the laboratory frame. The 96 mobile atoms retain all
        # three momentum components. Older engines sample the fixed atoms too.
        rng = torch.Generator(device=state.device).manual_seed(seed)
        momenta = torch.randn(state.positions.shape, device=state.device,
                              dtype=state.dtype, generator=rng)
        momenta *= (state.masses * kT).sqrt().unsqueeze(-1)
        momenta[fixed] = 0
        nh = nvt_nose_hoover_init(state, model, kT=kT, dt=dt, momenta=momenta, **kwargs)
        # The pinned 0.5.2 and 0.6.1 initializers otherwise use 324 and 285
        # DOF respectively. Recompute the first chain mass Q = N_dof kT tau^2.
        nh.chain.degrees_of_freedom = state.get_number_of_degrees_of_freedom()
        nh.chain = nh._chain_fns.update_mass(nh.chain, kT)
        return PinnedNVT.from_state(nh)

    # Passing an integrator tuple bypasses automatic tau conversion on both versions.
    tau = float(meta["thermostat_coupling_constant"]) * 0.001 * MetalUnits.time
    return state, (init, nvt_nose_hoover_step), dict(init_kwargs, tau=tau)
