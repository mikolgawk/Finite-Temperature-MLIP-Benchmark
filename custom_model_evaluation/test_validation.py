"""Offline protocol checks with synthetic snapshots. No model or MD run required."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from .validation import checks, legacy_md, report
from .validation.force_control import Replay


class ValidationTests(unittest.TestCase):
    def test_replay_requires_exact_coordinates_and_preserves_stored_forces(self):
        atoms = Atoms("CuAl", positions=[[0, 0, 0], [1, 2, 3]])
        key = atoms.positions.tobytes()
        forces = np.arange(6.0).reshape(2, 3)
        replay = Replay({key: (-3.0, forces)})
        replay.calculate(atoms)
        self.assertEqual(replay.seen, {key})
        self.assertEqual(replay.results["energy"], -3.0)
        np.testing.assert_array_equal(replay.results["forces"], forces)
        replay.results["forces"][0, 0] = 5
        self.assertEqual(forces[0, 0], 0)
        atoms.positions[1, 0] = np.nextafter(1.0, 2.0)
        with self.assertRaises(ValueError):
            replay.calculate(atoms)
        self.assertEqual(replay.seen, {key})

    def test_report_distinguishes_diverging_runs_from_scoring_disagreement(self):
        states = dict(saved=1419, first_position_difference_step=None, first_velocity_difference_step=None)
        delta = dict(rdf_error_pct=0.0, vdos_error_pct=0.0)
        data = dict(states=states, cli_minus_paper_run_pp=delta)
        self.assertIn("identical positions and velocities", report._run_comparison(data))
        states["first_position_difference_step"] = 12
        self.assertNotIn("identical positions", report._run_comparison(data))
        delta.update(rdf_error_pct=-0.25, vdos_error_pct=0.5)
        comparison = report._run_comparison(data)
        self.assertIn("-0.25 percentage points for RDF", comparison)
        self.assertIn("+0.5 for VDOS", comparison)

    def test_runner_only_changes_device_selection(self):
        source = legacy_md.SCRIPT.read_text()
        self.assertEqual(legacy_md.runner_source("cuda:0"), source)
        start = source.index("    if not torch.cuda.is_available():")
        stop = source.index("    model_name = MODEL_NAME", start)
        self.assertEqual(legacy_md.runner_source("cpu"),
                         source[:start] + '    device = "cpu"\n' + source[stop:])
        with self.assertRaises(ValueError):
            legacy_md.runner_source("other")
        with patch.object(legacy_md, "SCRIPT") as script:
            script.read_text.return_value = source.replace('device = "cuda:0"', 'device = "cuda"')
            with self.assertRaises(RuntimeError):
                legacy_md.runner_source("cpu")

    def test_score_tolerance_requires_all_four_identical_curves(self):
        values = {"rdf_error_pct": 0., "vdos_error_pct": 100.}
        curves = dict(rdf_reference=True, rdf_model=True, vdos_reference=True, vdos_model=True)
        close = dict(values, rdf_error_pct=checks.SCORE_ATOL_PP / 2)
        result = checks.compare_scores(values, close, curves)
        self.assertTrue(result["passed"])
        self.assertEqual(result["abs_difference_pp"]["rdf_error_pct"], close["rdf_error_pct"])
        for value in (2 * checks.SCORE_ATOL_PP, -1e-15, float("nan"), float("inf")):
            with self.subTest(value=value):
                other = dict(values, rdf_error_pct=value)
                self.assertFalse(checks.compare_scores(values, other, curves)["passed"])
        over = dict(values, vdos_error_pct=100.01)
        self.assertFalse(checks.compare_scores(over, over, curves)["passed"])
        self.assertFalse(checks.compare_scores(values, values, dict(curves, vdos_model=False))["passed"])
        curves.pop("rdf_reference")
        self.assertFalse(checks.compare_scores(values, values, curves)["passed"])


class FixedPredictionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.record = dict(precision="highest", checkpoint="test", state_sha256="a" * 64,
                           device="cpu", torch_threads=1, results=[
                               dict(frame=i, energy_eV=0., forces_eV_A=np.zeros((150, 3)).tolist())
                               for i in (0, 709, 1417)])
        (self.root / "cli-predictions.json").write_text(json.dumps(dict(self.record, path="cli")))

    def compare(self, **changes):
        record = dict(self.record, path="paper")
        record.update(changes)
        (self.root / "paper-predictions.json").write_text(json.dumps(record))
        return checks.fixed_predictions(self.root)

    def test_per_atom_and_cartesian_component_differences(self):
        self.record["results"][1].update(energy_eV=-15.)
        self.record["results"][1]["forces_eV_A"][0][2] = -3.
        first, middle, last = self.compare()["frames"]
        self.assertEqual(first["force_rms_difference_eV_A"], 0.)
        self.assertEqual(last["abs_energy_difference_eV_atom"], 0.)
        self.assertAlmostEqual(middle["abs_energy_difference_eV_atom"], .1)
        self.assertEqual(middle["max_abs_force_difference_eV_A"], 3.)
        self.assertAlmostEqual(middle["force_rms_difference_eV_A"], 3 / np.sqrt(450))

    def test_mismatched_provenance_and_frames(self):
        for field, value in dict(precision="high", state_sha256="b" * 64, path="cli",
                                 device="cuda:0", checkpoint="other", torch_threads=2).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare(**{field: value})
        with self.assertRaises(ValueError):
            self.compare(results=self.record["results"][:2])
        self.record["results"][1]["frame"] = 708
        with self.assertRaises(ValueError):
            self.compare()

    def test_malformed_predictions_cannot_broadcast_or_hide_nonfinite_values(self):
        for bad in (dict(forces_eV_A=[[0., 0., 0.]]), dict(energy_eV=float("inf")),
                    dict(forces_eV_A=np.full((150, 3), np.nan).tolist())):
            with self.subTest(field=next(iter(bad))), self.assertRaises(ValueError):
                first, middle, last = self.record["results"]
                self.compare(results=[first, dict(middle, **bad), last])


class StateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "trajectory.h5"
        self.atoms = Atoms("Cu69Zr69Al12", cell=[13.22] * 3, pbc=True)
        MaxwellBoltzmannDistribution(self.atoms, temperature_K=1500, rng=np.random.default_rng(42))
        self.write_timing()
        with h5py.File(self.path, "w") as f:
            data = f.create_group("data")
            data["atomic_numbers"] = self.atoms.numbers[None, :]
            data["masses"] = self.atoms.get_masses().astype("f4")[None, :]
            data["pbc"] = self.atoms.pbc
            data["cell"] = np.broadcast_to(self.atoms.cell.array.T.astype("f4"), (1419, 3, 3))
            data.create_dataset("positions", shape=(1419, 150, 3), dtype="f4")
            velocity = data.create_dataset("velocities", shape=(1419, 150, 3), dtype="f4")
            velocity[0] = self.atoms.get_velocities() * (1000 * units.fs)

    def write_timing(self, **changes):
        row = dict(system=legacy_md.SYSTEM, calculator=legacy_md.NAME + "-ase",
                   thermostat="Nose-Hoover", seconds_per_step=.1, temperature_K=1500,
                   time_step_fs=1., tau_fs=40, record_interval=1, seed=42, n_steps=1418)
        row.update(changes)
        path = self.path.with_name(f"md_timing_{legacy_md.NAME}-ase.csv")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)

    def test_both_writer_layouts_and_missing_step(self):
        _, _, temperatures = checks._states(self.path, self.atoms)
        self.assertEqual(len(temperatures), 1419)
        self.assertAlmostEqual(temperatures[0], self.atoms.get_temperature(), places=4)
        with h5py.File(self.path, "r+") as f:
            for key in ("positions", "velocities", "cell"):
                f[f"steps/{key}"] = np.arange(1419)
        np.testing.assert_array_equal(checks._states(self.path, self.atoms)[2], temperatures)
        with h5py.File(self.path, "r+") as f:
            f["steps/positions"][709] = 710
        with self.assertRaises(AssertionError):
            checks._states(self.path, self.atoms)

    def test_protocol_and_timing(self):
        for key, value in (("n_steps", 1417), ("seed", 43), ("tau_fs", 1),
                           ("seconds_per_step", 0), ("seconds_per_step", float("nan")),
                           ("seconds_per_step", float("inf"))):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.write_timing(**{key: value})
                checks._states(self.path, self.atoms)

    def test_initial_velocity_and_persistent_heating(self):
        with h5py.File(self.path, "r+") as f:
            f["data/velocities"][-1] = 1000.
        checks._states(self.path, self.atoms)  # A transient spike is insufficient.
        with h5py.File(self.path, "r+") as f:
            f["data/velocities"][-710:] = 1000.
        with self.assertRaisesRegex(ValueError, "heating"):
            checks._states(self.path, self.atoms)
        with h5py.File(self.path, "r+") as f:
            f["data/velocities"][0] = 0.
        with self.assertRaises(AssertionError):
            checks._states(self.path, self.atoms)


class CurveTests(unittest.TestCase):
    def test_independent_errors_on_common_grids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            radius = np.linspace(.01, 6.61, 500)
            energy = np.linspace(0., 1., 2049)
            for role, g, intensity in (("reference", 2., 2 * energy), ("model", 2.25, 2 - 2 * energy)):
                np.savetxt(root / f"rdf_{role}.csv", np.column_stack((radius, radius * 0 + g)),
                           header="r_A,g_r", delimiter=",")
                np.savetxt(root / f"vdos_{role}.csv",
                           np.column_stack((energy, energy, intensity, intensity)),
                           header="wave,energy,raw,normalized", delimiter=",")
            self.assertEqual(checks.curve_scores(root), dict(rdf_error_pct=25., vdos_error_pct=50.))
            model = root / "vdos_model.csv"
            values = np.loadtxt(model, delimiter=",")
            values[:, -1] *= 2
            np.savetxt(model, values, header="wave,energy,raw,normalized", delimiter=",")
            with self.assertRaises(AssertionError):
                checks.curve_scores(root)
