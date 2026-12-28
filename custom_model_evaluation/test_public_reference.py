"""Synthetic schema-2 archive and ASE round trips. No network or reference downloads."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from ase.io import read

from custom_model_evaluation.public_reference import CUZRAL, write_public_reference
from custom_model_evaluation.reference_validation import verify_reference
from paper_v2_configs.pressures.pressure_evaluator import _pressure_row
from paper_v2_configs.vdos import get_normalized_VDOS as vdos


class PublicReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "test.h5"
        self.destination = Path(directory.name) / "traj.extxyz"
        self.metadata = dict(n_frames=7, timestep=0.5, temperature=350)
        self.cell = np.array([[12., 0., 0.], [0.5, 13., 0.], [0.7, -0.02, 14.]])

    def archive(self, name="example", frames=7, natoms=2, stress=True):
        with h5py.File(self.source, "w") as archive:
            group = archive.create_group(name)
            group.attrs.update(schema=2, temperature_kelvin=350., dt_fs=0.5)
            group["atomic_numbers"] = np.full(natoms, 47)
            group["pbc"] = [True, True, True]
            group["cell"] = np.tile(self.cell, (frames, 1, 1))
            packed = np.zeros((frames, natoms, 3), dtype=np.float32)
            packed[:, 0] = [-0., -122345., 100011.]
            packed[:, 1, 0] = np.arange(frames, dtype=np.float32)
            group["positions_scaled"] = packed
            group["positions_scaled"].attrs.update(divisor=100000, units="angstrom")
            if stress:
                group["stress"] = np.arange(frames * 6, dtype=np.float64).reshape(frames, 6) / 997
        return packed.astype(np.float64) / 100000

    def test_signed_zero_lattice_stress_and_analysis_readers(self):
        positions = self.archive()
        write_public_reference(self.source, self.destination, "example", self.metadata)
        self.assertEqual(verify_reference(self.destination, "example", self.metadata)["frames"], 7)
        frames = read(self.destination, index=":")
        for i, atoms in enumerate(frames):
            np.testing.assert_array_equal(atoms.positions.view("u8"), positions[i].view("u8"))
            np.testing.assert_array_equal(atoms.cell.array, self.cell)
            np.testing.assert_array_equal(atoms.pbc, [True, True, True])
            np.testing.assert_array_equal(atoms.numbers, [47, 47])
            stress = np.arange(i * 6, (i + 1) * 6, dtype=float) / 997
            np.testing.assert_array_equal(atoms.get_stress(), stress)
            pressure = _pressure_row(atoms.get_stress(voigt=False), "example")
            self.assertAlmostEqual(pressure["pressure_GPa"], -stress[:3].mean() * 160.21766208)
            self.assertEqual(atoms.info["reference_source"], "matbench_discovery")
            self.assertEqual(set(atoms.calc.results), {"stress"})
        np.testing.assert_allclose(vdos.load_reference_positions(self.destination), positions, atol=1e-12)
        rdf = import_module("paper_v2_configs.rdfs.get-rdf-and-results-by-system-type-same-simulation-length")
        np.testing.assert_allclose(rdf.load_reference_trajectory(self.destination).xyz, positions / 10, rtol=1e-6)
        with self.assertRaises(FileExistsError):
            write_public_reference(self.source, self.destination, "example", self.metadata)

    def test_only_verified_cuzral_selection_can_trim(self):
        self.archive(CUZRAL, frames=2718, natoms=150)
        settings = dict(self.metadata, n_frames=1418)
        with self.assertRaisesRegex(ValueError, "expected 1417"):
            write_public_reference(self.source, self.destination, CUZRAL, dict(settings, n_frames=1417))
        write_public_reference(self.source, self.destination, CUZRAL, settings)
        self.assertEqual(verify_reference(self.destination, CUZRAL, settings)["frames"], 1418)
        self.assertAlmostEqual(read(self.destination, index=-1).positions[1, 0], 1417 / 100000)

    def test_incompatible_cuau_and_unavailable_group(self):
        key = "bulkCuAu_500K-Artrith_VASP"
        self.archive(key, frames=625, stress=False)
        with self.assertRaisesRegex(ValueError, "625 frames, expected 1105"):
            write_public_reference(self.source, self.destination, key, dict(self.metadata, n_frames=1105))
        with self.assertRaisesRegex(ValueError, "absent"):
            write_public_reference(self.source, self.destination, "H_1050K_Rupp_QE", self.metadata)
        self.assertFalse(self.destination.exists())

    def test_required_or_unavailable_stress(self):
        self.archive(stress=False)
        with self.assertRaisesRegex(ValueError, "stress"):
            write_public_reference(self.source, self.destination, "example", self.metadata)
        self.archive("anthracene_293K_Sharma_S", stress=False)
        write_public_reference(self.source, self.destination, "anthracene_293K_Sharma_S", self.metadata)
        self.assertIsNone(read(self.destination, index=0).calc)

    def test_incompatible_metadata_or_corrupt_positions(self):
        self.archive()
        for field, value, reason in (("temperature", 351, "temperature_kelvin"),
                                     ("timestep", 1, "dt_fs"), ("natoms", 108, "atoms")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                write_public_reference(self.source, self.destination, "example", {**self.metadata, field: value})
        with h5py.File(self.source, "a") as archive:
            archive["example/positions_scaled"][2, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "invalid scaled positions"):
            write_public_reference(self.source, self.destination, "example", self.metadata)
        self.assertFalse(self.destination.exists())
