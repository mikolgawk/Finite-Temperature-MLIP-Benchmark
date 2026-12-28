"""CPU regression checks for single-system custom-model scores."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import read, write

from custom_model_evaluation.evaluations import CONFIG, evaluate_pressure, evaluate_rmse


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.ref = root / "traj.extxyz"
        self.h5 = root / "model.h5"
        self.out = root / "scores"
        self.meta = dict(timestep=1.0, n_frames=2)
        self.system = "bulkAg_600K_Kapil"

    def test_per_atom_energy_and_raw_force_components(self):
        frames = []
        for x in [1., 2., 50.]:
            atoms = Atoms("Ag2", cell=[4.] * 3, pbc=True)
            atoms.set_constraint(FixAtoms(indices=[0]))
            atoms.calc = SinglePointCalculator(atoms, energy=2*x,
                                               forces=np.array([[x, 0., 0.], [0., 0., 0.]]))
            frames.append(atoms)
        write(self.ref, frames)

        def identity(atoms):
            return 0., np.zeros((len(atoms), 3))

        scores = evaluate_rmse(self.ref, dict(self.meta, source_n_frames=3), self.system, identity, self.out)
        self.assertAlmostEqual(scores["energy_rmse_ev_atom"], np.sqrt(5 / 2))
        self.assertAlmostEqual(scores["force_rmse_ev_angstrom"], np.sqrt(5 / 12))
        self.assertEqual(len(rows(self.out / "rmse_frames.csv")), 2)
        prefix = dict(self.meta, n_frames=3, vdos_contiguous_prefix_frames=2)
        self.assertEqual(scores, evaluate_rmse(self.ref, prefix, self.system, identity, self.out))
        with self.assertRaisesRegex(ValueError, "found 3"):
            evaluate_rmse(self.ref, {"n_frames": 4}, self.system, identity, self.out)

    def test_isolated_hydrogen_is_corrected_once_per_atom(self):
        single = read(CONFIG / "data/Hydrogen_E0/isolated_atom_H.extxyz")
        ref_energy = float(single.info["REF_energy"])
        atoms = Atoms("H2")
        atoms.info["REF_energy"] = 2 * ref_energy
        atoms.arrays["REF_forces"] = np.zeros((2, 3))
        write(self.ref, [atoms, atoms])

        def predict(frame):
            return len(frame) * (ref_energy + 3), np.zeros((len(frame), 3))

        scores = evaluate_rmse(self.ref, self.meta, "H_1050K_Rupp_QE", predict, self.out)
        self.assertAlmostEqual(scores["energy_rmse_ev_atom"], 0.)
        self.assertAlmostEqual(float(rows(self.out / "rmse_frames.csv")[0]["isolated_offset_ev"]), 6.)

    def test_nonfinite_prediction_does_not_publish_partial_rmse(self):
        atoms = Atoms("Ag")
        atoms.calc = SinglePointCalculator(atoms, energy=0., forces=np.zeros((1, 3)))
        write(self.ref, [atoms, atoms])
        energies = iter([1., np.nan])
        with self.assertRaisesRegex(ValueError, "RMSE frame 1"):
            evaluate_rmse(self.ref, self.meta, self.system,
                          lambda _: (next(energies), np.zeros((1, 3))), self.out)
        self.assertFalse((self.out / "rmse_frames.csv").exists())

    def pressure_inputs(self):
        frames = []
        for value in [100., 1., 2.]:
            atoms = Atoms("Ag", pbc=True, cell=[4.] * 3)
            atoms.calc = SinglePointCalculator(atoms, stress=np.array([value, value, 100., 0., 0., 0.]))
            frames.append(atoms)
        write(self.ref, frames)
        with h5py.File(self.h5, "w") as h:
            h["data/positions"] = np.zeros((3, 1, 3))
            h["data/atomic_numbers"] = [[47]]
            h["data/cell"] = np.repeat(np.eye(3)[None] * 4, 3, axis=0)
            h["data/pbc"] = [True] * 3
            h.attrs["first_step"] = 1

    def test_pressure_uses_common_window_and_difference_of_means(self):
        self.pressure_inputs()
        for explicit in [False, True]:
            if explicit:
                with h5py.File(self.h5, "a") as h:
                    h.attrs["first_step"] = 500
                    h["steps/positions"] = [1, 2, 3]
            values = iter([2., 1., 999.])

            def stress(_):
                value = next(values)
                return np.diag([value, value, -50.])

            scores = evaluate_pressure(self.ref, self.h5, dict(self.meta, n_frames=3),
                                       "TiSe2_400K_Ivor_VASP", stress, self.out)
            self.assertAlmostEqual(scores["pressure_error_pct"], 0.)
            self.assertAlmostEqual(scores["pressure_mae_gpa"], 0.)
            ref = rows(self.out / "pressure_reference.csv")
            model = rows(self.out / "pressure_model.csv")
            self.assertEqual([float(r["time_fs"]) for r in ref], [1., 2.])
            self.assertEqual([float(r["time_fs"]) for r in model], [1., 2.])
            self.assertAlmostEqual(float(model[0]["pressure_GPa"]), -2 * 160.21766208)

    def test_disjoint_pressure_distribution_and_invalid_timestamps(self):
        self.pressure_inputs()
        callback = lambda _: [0.] * 6
        args = self.ref, self.h5, self.meta, self.system, callback, self.out
        result = evaluate_pressure(*args)
        self.assertEqual(result["pressure_error_pct"], 100.)
        self.assertAlmostEqual(result["pressure_mae_gpa"], 34 * 160.21766208)
        with h5py.File(self.h5, "a") as h:
            h["steps/positions"] = [1, 1, 2]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            evaluate_pressure(*args)

    def test_unavailable_model_stress_and_mismatched_atoms(self):
        self.pressure_inputs()

        def no_stress(_):
            raise NotImplementedError("Model lacks stress")

        args = self.ref, self.h5, self.meta, self.system, no_stress, self.out
        with self.assertRaisesRegex(NotImplementedError, "lacks stress"):
            evaluate_pressure(*args)
        with h5py.File(self.h5, "a") as h:
            h["data/atomic_numbers"][0] = [79]
        with self.assertRaisesRegex(ValueError, "atomic identities"):
            evaluate_pressure(*args)
        self.assertFalse((self.out / "pressure_model.csv").exists())

    def test_unavailable_reference_stress(self):
        with self.assertRaisesRegex(ValueError, "no reference stress"):
            evaluate_pressure(self.ref, self.h5, dict(self.meta, stress_print_stride=None),
                              self.system, None, self.out)


if __name__ == "__main__":
    unittest.main()
