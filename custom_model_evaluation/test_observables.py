"""Small CPU fixtures for custom-model RDF and VDOS comparisons."""

from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from ase import Atoms
from ase.io import write

from custom_model_evaluation.observables import rdf, vdos


class ObservableTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.ref = root / "traj.extxyz"
        self.model = root / "run.h5"
        self.out = root / "scores"
        self.meta = {"timestep": 0.5, "position_print_stride": 1}
        t = np.arange(64)
        # Two distinct spectral peaks. The first atom repeatedly crosses x = 0.
        x = np.zeros((len(t), 2, 3))
        x[:, 0, 0] = 0.2 * np.sin(2 * np.pi * t / 8)
        x[:, 1, 0] = 2.0 + 0.3 * np.cos(2 * np.pi * t / 12)
        self.x = np.round(x, 7)
        write(self.ref, [Atoms("AgCu", positions=frame % 8, cell=[8]*3, pbc=True)
                         for frame in self.x])

    def write_model(self, x):
        with h5py.File(self.model, "w") as h5:
            h5["data/positions"] = x % 8
            h5["data/atomic_numbers"] = [[47, 29]]
            h5["data/cell"] = np.eye(3)[None] * 8
            h5["data/pbc"] = [True] * 3
            # VDOS must ignore the recorded velocities.
            h5["data/velocities"] = np.zeros_like(x)

    def test_shorter_model_and_audited_reference_prefix(self):
        for n, prefix in [(32, None), (64, 32), (68, None)]:
            with self.subTest(n=n, prefix=prefix):
                samples = np.resize(self.x, (n, 2, 3))
                samples[prefix or len(self.x):, 1, 0] += 1
                self.write_model(samples)
                meta = dict(self.meta, vdos_contiguous_prefix_frames=prefix)
                args = self.ref, self.model, meta, self.out
                self.assertAlmostEqual(rdf(*args)["rdf_error_pct"], 0, places=5)
                self.assertAlmostEqual(vdos(*args)["vdos_error_pct"], 0, places=6)
                signature = json.loads((self.out / "vdos_model.csv.json").read_text())["signature"]
                self.assertEqual(signature["input_frames"], min(n, prefix or len(self.x)))
                self.assertEqual(signature["velocity_frames"], signature["input_frames"] - 2)
                self.assertEqual(signature["timestep_fs"], 0.5)
                for kind in ("reference", "model"):
                    curve = np.loadtxt(self.out / f"rdf_{kind}.csv", delimiter=",", skiprows=1)
                    self.assertEqual(curve.shape, (500, 2))

    def test_metadata_frame_selection_and_incomplete_reference(self):
        samples = self.x.copy()
        samples[32:, 1, 0] *= 1.5
        self.write_model(samples)
        for metric, key in ((rdf, "rdf_error_pct"), (vdos, "vdos_error_pct")):
            with self.subTest(metric=metric):
                result = metric(self.ref, self.model, dict(self.meta, n_frames=32), self.out)
                self.assertAlmostEqual(result[key], 0, places=6)
                with self.assertRaisesRegex(ValueError, "65 reference frames"):
                    metric(self.ref, self.model, dict(self.meta, n_frames=65), self.out)

    def test_perturbed_trajectory_matches_paper_kernels(self):
        from paper_v2_configs.vdos import get_normalized_VDOS as vd
        rd = import_module(
            "paper_v2_configs.rdfs.get-rdf-and-results-by-system-type-same-simulation-length"
        )
        shifted = self.x.copy()
        shifted[:, 1, 0] = 2.1 + 0.1 * np.cos(2 * np.pi * np.arange(64) / 6)
        self.write_model(shifted)
        args = self.ref, self.model, self.meta, self.out
        reference = rd.compute_rdf(rd.load_reference_trajectory(self.ref), nbins=500)
        prediction = rd.compute_rdf(rd.load_mlip_trajectory(self.model, 64), nbins=500)
        expected_rdf = rd.rdf_error(reference, prediction)
        self.assertGreater(expected_rdf, 0)
        self.assertAlmostEqual(rdf(*args)["rdf_error_pct"], expected_rdf)
        spectra = [
            vd.compute_vdos(x, 0.5, samples_are_velocities=False, estimator="welch",
                            weighting="mass", masses=vd.standard_atomic_masses([47, 29]),
                            window_fs=2000, min_segments=4, overlap=0.5, pad_factor=4)
            for x in (self.x, shifted)
        ]
        expected_vdos, _ = vd.vdos_similarity(*spectra)
        self.assertGreater(expected_vdos, 0)
        self.assertAlmostEqual(vdos(*args)["vdos_error_pct"], expected_vdos)
        for name, spectrum in zip(("reference", "model"), spectra):
            curve = np.loadtxt(self.out / f"vdos_{name}.csv", delimiter=",", skiprows=1)
            np.testing.assert_allclose(curve[:, [1, 3]].T, vd.normalized_spectrum(*spectrum),
                                       atol=1e-10)

    def test_reject_invalid_pairs(self):
        self.write_model(self.x[:4])
        with self.assertRaisesRegex(ValueError, "five"):
            vdos(self.ref, self.model, self.meta, self.out)
        self.write_model(self.x)
        with h5py.File(self.model, "r+") as h5:
            h5["data/atomic_numbers"][0] = [29, 47]
        for metric in (rdf, vdos):
            with self.subTest(metric=metric), self.assertRaisesRegex(ValueError, "identities"):
                metric(self.ref, self.model, self.meta, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
