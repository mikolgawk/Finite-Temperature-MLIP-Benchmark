"""Exercise the ASE Pt/water runner with synthetic forces and no MLIP weights."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import write

from pt_water import PT_WATER, apply_reference_settings


class UniformForce(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        forces = np.full_like(atoms.positions, 0.1)
        self.results = {"energy": -np.sum(atoms.positions * forces), "forces": forces}


@unittest.skipUnless(importlib.util.find_spec("ase.md.nose_hoover_chain")
                     and importlib.util.find_spec("torch"), "requires ASE >= 3.26 and torch")
class ChgnetPtWaterTests(unittest.TestCase):
    def setUp(self):
        from md_eager import md_chgnet_force_only as runner

        self.runner = runner
        self.meta = json.loads(runner.METADATA_FILE.read_text())[PT_WATER]
        self.fixed = np.arange(72, 84)
        self.atoms = Atoms("H48O24Pt36", cell=[8, 9, 36], pbc=True)
        self.atoms.positions[72:, 2] = np.repeat([10., 12., 14.], 12)
        self.atoms.set_constraint(FixAtoms(indices=self.fixed))
        self.atoms.calc = UniformForce()

    def test_fixed_momenta_and_mobile_thermostat(self):
        atoms = self.atoms
        apply_reference_settings(atoms, PT_WATER, self.meta)
        atoms.set_momenta(np.ones_like(atoms.positions) * 0.03, apply_constraint=False)
        md = self.runner.make_integrator(atoms, "Nose-Hoover", 380., 1., 40.,
                                         np.random.default_rng(42))
        expected_q = 288 * units.kB * 380 * (40 * units.fs)**2
        self.assertAlmostEqual(md._thermostat._Q[0], expected_q)
        initial = atoms.get_positions()
        for _ in range(10):
            np.testing.assert_array_equal(md._p[self.fixed], 0.)
            np.testing.assert_array_equal(md._q[self.fixed], initial[self.fixed])
            md.step()
        np.testing.assert_array_equal(atoms.get_momenta()[self.fixed], 0.)
        np.testing.assert_array_equal(atoms.positions[self.fixed], initial[self.fixed])
        self.assertFalse(np.array_equal(atoms.positions[0], initial[0]))

    @unittest.skipUnless(importlib.util.find_spec("torch_sim"), "requires TorchSim HDF5 writer")
    def test_output_includes_reference_masses_and_stationary_layer_from_step_zero(self):
        import h5py

        runner = self.runner
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trajectory = root / "traj.extxyz"
            write(trajectory, self.atoms)
            meta = dict(self.meta, initfile_path=str(trajectory), n_frames=10, trajectory_length_ps=0.010)
            metadata_file = root / "metadata.json"
            metadata_file.write_text(json.dumps({PT_WATER: meta}))
            with (patch.object(runner, "METADATA_FILE", metadata_file),
                  patch.object(runner, "OUT_ROOT", root),
                  patch.object(runner, "build_calculator", return_value=UniformForce()),
                  patch.object(runner, "synchronize_cuda"),
                  patch.object(runner.torch.cuda, "is_available", return_value=True)):
                runner.main()
            with h5py.File(root / PT_WATER / "nvt_chgnet-force-only-ase.h5") as h5:
                np.testing.assert_allclose(h5["data/masses"][0],
                                           np.repeat([2., 16., 195.08], [48, 24, 36]))
                positions = h5["data/positions"][:]
                velocities = h5["data/velocities"][:]
                self.assertEqual(positions.shape, (11, 108, 3))
                np.testing.assert_array_equal(positions[:, self.fixed] - positions[0, self.fixed], 0.)
                np.testing.assert_array_equal(velocities[:, self.fixed], 0.)
                self.assertTrue(np.any(velocities[0, 0]))
