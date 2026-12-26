"""CPU regression checks for the shared TorchSim Pt/water path."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from ase.io import read

from pt_water import PT_WATER, apply_reference_settings, initial_structure, initialize_md

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "data/ref-trajs/md_metadata.json").read_text())[PT_WATER]


class Harmonic:
    """A nonzero force on every site makes missed constraints observable."""
    def __init__(self, state):
        self.device, self.dtype = state.device, state.dtype
        self.x = state.positions.clone()

    def __call__(self, state):
        d = state.positions - self.x
        return {"energy": 0.5 * (d**2).sum().reshape(1), "forces": 0.1 - d}


class PtWaterTests(unittest.TestCase):
    def setUp(self):
        path = initial_structure(META)
        if path.is_file():
            self.atoms = read(path, index=0)
            return
        # Exercise the same constraint and mass checks without downloading AIMD.
        from ase import Atoms
        from ase.constraints import FixAtoms
        self.atoms = Atoms("H48O24Pt36", cell=[12., 9., 24.], pbc=True)
        for i in range(108):
            self.atoms.positions[i] = (1 + 3*(i % 4), 1 + 3*((i // 4) % 3),
                                       1 + 2*((i // 12 + 3) % 9))
        self.atoms.set_constraint(FixAtoms(indices=range(72, 84)))

    def test_require_real_bottom_layer(self):
        from ase.constraints import FixAtoms
        for constraint in [None, FixAtoms(indices=range(84, 96))]:
            self.atoms.set_constraint(constraint)
            with self.assertRaises(ValueError):
                apply_reference_settings(self.atoms, PT_WATER, META)

    def test_other_systems_preserve_input(self):
        before = self.atoms.get_masses().copy()
        self.assertEqual(apply_reference_settings(self.atoms, "other", {}), [])
        np.testing.assert_array_equal(before, self.atoms.get_masses())

    @unittest.skipUnless(find_spec("torch_sim"), "Requires optional TorchSim MD dependencies")
    def test_thermostat_and_hdf5(self):
        import torch
        import torch_sim as ts
        from torch_sim.units import MetalUnits
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                state, integrator, kwargs = initialize_md(
                    self.atoms, PT_WATER, META, torch.device("cpu"), dtype, 42,
                    ts.Integrator.nvt_nose_hoover,
                    dict(chain_length=1, chain_steps=1, sy_steps=3, tau=0.04))
                filename = str(Path(directory) / "test.h5")
                nh = ts.integrate(
                    system=state, model=Harmonic(state), integrator=integrator,
                    n_steps=10, temperature=380, timestep=0.001, init_kwargs=kwargs,
                    trajectory_reporter={"filenames": [filename], "state_frequency": 1,
                                         "state_kwargs": {"save_velocities": True,
                                                          "save_forces": False}},
                    pbar=False)
                self.assertEqual(nh.chain.degrees_of_freedom.item(), 288)
                np.testing.assert_allclose(nh.chain.tau * 1000 / MetalUnits.time, 40, rtol=1e-5)
                np.testing.assert_allclose(nh.chain.masses[0, 0],
                    288 * 380 * MetalUnits.temperature * (0.04 * MetalUnits.time)**2, rtol=1e-5)
                with h5py.File(filename) as f:
                    coords, vel, temp, ke, masses = [f["data"][k][:] for k in
                        ("positions", "velocities", "temperature", "kinetic_energy", "masses")]
                    self.assertEqual(len(coords), 11)
                    self.assertTrue((coords[:, 72:84] == coords[0, 72:84]).all())
                    self.assertTrue((vel[:, 72:84] == 0).all())
                    self.assertTrue((coords[-1, 84:] != coords[0, 84:]).any())
                    np.testing.assert_allclose(masses[0], [2.] * 48 + [16.] * 24 + [195.08] * 36)
                    np.testing.assert_allclose(2 * ke / temp / MetalUnits.temperature, 288, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
