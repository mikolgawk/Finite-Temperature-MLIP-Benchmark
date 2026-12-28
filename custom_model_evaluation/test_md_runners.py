"""CPU checks for the custom MD paths, without model weights or reference downloads."""

import csv
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import write

from custom_model_evaluation.md_eager import _ase_runner as ase_md
from custom_model_evaluation.md_eager import _torchsim_runner as ts_md
from custom_model_evaluation.md_eager._validation import (
    MDIntegrationError, UnstableTrajectory, audit_trajectory,
)
from paper_v2_configs.pt_water import PT_WATER


class UniformForce(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        forces = np.full_like(atoms.positions, 0.1)
        self.results = {"energy": -np.sum(atoms.positions * forces), "forces": forces}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        atoms = Atoms("H48O24Pt36", cell=[8, 9, 36], pbc=True)
        atoms.positions[72:, 2] = np.repeat([10., 12., 14.], 12)
        atoms.set_constraint(FixAtoms(indices=range(72, 84)))
        self.atoms = atoms
        write(self.root / "traj.extxyz", atoms)
        meta = json.loads(ase_md.DEFAULT_METADATA.read_text())[PT_WATER]
        meta["initfile_path"] = str(self.root / "traj.extxyz")
        args = SimpleNamespace(
            model_name="test", output_root=self.root, force=False, max_steps=10,
            engine_label="test", no_warmup=False, no_progress=True,
        )
        self.run_kwargs = dict(name=PT_WATER, meta=meta, args=args,
                               metadata_file=ase_md.DEFAULT_METADATA, ref_root=self.root)

    def check_output(self, name):
        path = self.root / PT_WATER
        with h5py.File(path / f"nvt_{name}.h5") as h5:
            np.testing.assert_allclose(h5["data/masses"][0],
                                       np.repeat([2., 16., 195.08], [48, 24, 36]))
            positions = h5["data/positions"][:]
            self.assertEqual(positions.shape, (11, 108, 3))
            np.testing.assert_array_equal(positions[:, 72:84] - positions[0, 72:84], 0.)
            np.testing.assert_array_equal(h5["data/velocities"][:, 72:84], 0.)
            self.assertTrue(np.any(positions[0, 0] != positions[-1, 0]))
            self.assertGreater(h5.attrs["peak_temperature_K"], 200.)
            self.assertLess(h5.attrs["peak_temperature_K"], 800.)
        with (path / f"md_timing_{name}.csv").open() as stream:
            row, = csv.DictReader(stream)
            self.assertEqual(list(row), [
                "calculator", "system", "temperature_K", "n_steps", "time_step_fs",
                "thermostat", "tau_fs", "record_interval", "elapsed_seconds",
                "seconds_per_step", "engine", "seed",
            ])
            self.assertEqual(row["calculator"], name)
            self.assertEqual(row["system"], PT_WATER)
            self.assertEqual(int(row["n_steps"]), 10)
            self.assertEqual(float(row["tau_fs"]), 40)
            self.assertEqual(row["engine"], "test")
            self.assertEqual(int(row["seed"]), 42)
            self.assertRegex(row["elapsed_seconds"], r"^\d+\.\d{6}$")
            self.assertRegex(row["seconds_per_step"], r"^\d+\.\d{9}$")
            self.assertGreater(float(row["seconds_per_step"]), 0.)
            self.assertAlmostEqual(float(row["elapsed_seconds"]),
                                   10 * float(row["seconds_per_step"]), delta=1e-6)

    def check_progress(self, runner, name, **kwargs):
        # Replay with a coarser output cadence. Progress counts actual integration
        # steps and the enabled observer must leave every saved state unchanged.
        path = self.root / PT_WATER / f"nvt_{name}.h5"
        with h5py.File(path) as original:
            baseline = {key: original["data"][key][::2] for key in ("positions", "velocities")}
        updates = []
        args = self.run_kwargs["args"]
        args.force = True
        args.progress = lambda done, total: updates.append((done, total))
        self.run_kwargs["meta"]["position_print_stride"] = 2
        runner.run_system(**self.run_kwargs, **kwargs)
        self.assertEqual(updates, [(i, 10) for i in range(1, 11)])
        with h5py.File(path) as replay:
            for key, expected in baseline.items():
                np.testing.assert_array_equal(replay["data"][key][:], expected)

    def test_ase(self):
        calc = UniformForce()
        with self.assertRaisesRegex(ValueError, "stress"):
            ase_md.validate_calculator(calc)
        ase_md.validate_calculator(calc, allow_stress=True)
        md = ase_md.make_integrator(self.atoms, "Nose-Hoover", 380., 1., 40., None)
        self.assertAlmostEqual(md._thermostat._Q[0], 288 * units.kB * 380 * (40 * units.fs)**2)
        ase_md.run_system(**self.run_kwargs, calculator=calc)
        self.check_output("test-ase")
        self.check_progress(ase_md, "test-ase", calculator=UniformForce())

    def test_only_integration_failures_receive_md_penalties(self):
        class Faulty(UniformForce):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                if self.atoms.positions[0].any() or self.fail_warmup:
                    raise self.error("model failed")

        self.run_kwargs["args"].force = True
        for error, warmup, expected in [
            (RuntimeError, False, MDIntegrationError),
            (RuntimeError, True, RuntimeError),
            (OSError, False, OSError),
            (MemoryError, False, MemoryError),
        ]:
            with self.subTest(error=error, warmup=warmup):
                calc = Faulty()
                calc.fail_warmup = warmup
                calc.error = error
                with self.assertRaises(expected) as caught:
                    ase_md.run_system(**self.run_kwargs, calculator=calc)
                self.assertIs(type(caught.exception), expected)
                if expected is MDIntegrationError:
                    self.assertIsInstance(caught.exception.__cause__, error)

    def test_no_completed_output_on_nonfinite_energy(self):
        class BadEnergy(UniformForce):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                if self.atoms.positions[0].any():
                    self.results["energy"] = np.nan

        with self.assertRaisesRegex(UnstableTrajectory, "Non-finite"):
            ase_md.run_system(**self.run_kwargs, calculator=BadEnergy())
        self.assertFalse((self.root / PT_WATER / "md_timing_test-ase.csv").exists())
        self.assertFalse((self.root / PT_WATER / "nvt_test-ase.h5").exists())

    @unittest.skipUnless(find_spec("torch_sim"), "Requires TorchSim")
    def test_torchsim(self):
        import torch
        import torch_sim as ts

        class Model:
            device = torch.device("cpu")
            dtype = torch.float32
            compute_stress = True

            def __call__(self, state):
                forces = torch.full_like(state.positions, 0.1)
                return {"energy": -(forces * state.positions).sum().reshape(1), "forces": forces}

        model = Model()
        with self.assertRaisesRegex(ValueError, "shape"):
            ts_md.validate_prediction({"energy": torch.tensor(1.), "forces": torch.ones(2, 3)}, 2)
        with self.assertRaisesRegex(ValueError, "stress"):
            ts_md.validate_model_configuration(model, model.device, model.dtype)
        ts_md.validate_model_configuration(model, model.device, model.dtype, allow_stress=True)
        _, kwargs, _ = ts_md.make_integrator(ts, "Nose-Hoover", 40.)
        scale = ts.units.MetalUnits.time if ts.__version__.startswith("0.5.") else 1.
        self.assertAlmostEqual(kwargs["tau"], .04 * scale)
        ts_md.run_system(**self.run_kwargs, model=model, device=model.device, dtype=model.dtype)
        self.check_output("test")
        self.check_progress(ts_md, "test", model=model, device=model.device, dtype=model.dtype)


class AuditTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("tables"), "Requires PyTables")
    def test_torchsim_periodic_flags(self):
        import tables
        from paper_v2_configs.pressures.pressure_evaluator import _frames
        from paper_v2_configs.vdos.get_normalized_VDOS import load_mlip_samples

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory.h5"
            with tables.open_file(path, "w") as h5:
                group = h5.create_group("/", "data")
                # TorchSim's PyTables writer encodes bools as one-bit HDF5 bitfields.
                h5.create_array(group, "pbc", np.array([True, False, True]))
                h5.create_array(group, "atomic_numbers", np.array([[47]]))
                h5.create_array(group, "cell", np.tile(np.eye(3) * 8, (2, 1, 1)))
                h5.create_array(group, "positions", np.array([[[7., 7., 7.]], [[0., 0., 0.]]]))

            _, _, _, atoms = next(_frames(path, {"timestep": 1}, 1))
            np.testing.assert_array_equal(atoms.pbc, [True, False, True])
            positions, _ = load_mlip_samples(path, 2)
            np.testing.assert_allclose(positions[1, 0], [8., 0., 8.], atol=1e-12)

    def test_temperature_units_transient_spikes_and_invalid_states(self):
        for engine, scale in [("ase", 1000 * units.fs), ("torchsim", 1.)]:
            with self.subTest(engine=engine), TemporaryDirectory() as temp:
                path = Path(temp) / "test.h5"
                with h5py.File(path, "w") as h5:
                    h5.attrs["engine"] = engine
                    h5["data/positions"] = np.zeros((4, 2, 3))
                    h5["data/cell"] = np.tile(np.eye(3), (4, 1, 1))
                    h5["data/atomic_numbers"] = [[1, 1]]
                    h5["data/masses"] = [[1., 1.]]
                    v = np.zeros((4, 2, 3))
                    v[:, 0, 0] = np.sqrt(3 * units.kB * np.array([600., 9000., 9000., 700.])) * scale
                    h5["data/velocities"] = v
                audit_trajectory(path, 6, 2, 300.)
                with h5py.File(path, "r+") as h5:
                    self.assertAlmostEqual(h5.attrs["peak_temperature_K"], 9000.)
                    self.assertEqual(h5.attrs["frames_over_10x_target"], 2)
                    h5["data/velocities"][-1] = v[1]
                with self.assertRaisesRegex(UnstableTrajectory, "10x"):
                    audit_trajectory(path, 6, 2, 300.)
                with h5py.File(path, "r+") as h5:
                    h5["data/positions"][2] = np.nan
                with self.assertRaisesRegex(UnstableTrajectory, "Non-finite positions"):
                    audit_trajectory(path, 6, 2, 300.)
                with self.assertRaisesRegex(ValueError, "shape"):
                    audit_trajectory(path, 8, 2, 300.)


if __name__ == "__main__":
    unittest.main()
