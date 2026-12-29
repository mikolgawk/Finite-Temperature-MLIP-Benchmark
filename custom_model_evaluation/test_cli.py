"""End-to-end command checks on small labelled cells, without downloaded data."""

import csv
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write

from .cli import main, parse_args, select_inputs
from .md_eager._validation import MDIntegrationError, UnstableTrajectory
from .model_adapter import Adapter

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "out"
        self.loader = "ase.calculators.emt:EMT"
        self.metadata = self.root / "md_metadata.json"
        self.args = ["--name", "example", "--device", "cpu", "--output-dir", str(self.output)]

    def reference(self, elements=("Ag",), stress=True):
        catalog = {}
        for i, element in enumerate(elements):
            key = f"bulk{element}_test"
            path = self.root / key / "traj.extxyz"
            path.parent.mkdir()
            frames = []
            for n in range(12):
                atoms = bulk(element, cubic=True).repeat((2, 2, 2 + i))
                atoms.rattle(stdev=0.02, seed=10 + n)
                atoms.calc = EMT()
                atoms.get_forces()
                frames.append(atoms)
            write(path, frames)
            catalog[key] = dict(initfile_path=f"{key}/traj.extxyz", temperature=600,
                                timestep=1, trajectory_length_ps=0.012, n_frames=12,
                                thermostat_type="Nose-Hoover", thermostat_coupling_constant=40,
                                position_print_stride=1, stress_print_stride=1 if stress else None)
        self.metadata.write_text(json.dumps(catalog))
        self.args.extend(["--metadata", str(self.metadata)])

    def invoke(self, *options):
        return main([*self.args, "--model", str(self.loader), *options])

    def test_system_selection(self):
        def selected(*options):
            return select_inputs(parse_args(["--list-systems", *options]))

        self.assertEqual(len(selected()), 14)
        self.assertEqual(len(selected("--include-molecular-crystals")), 19)
        self.assertEqual(list(selected("--system", "bulkAg", "--system", "bulkAu", "bulkAg")),
                         ["bulkAg_600K_Kapil", "bulkAu_1500K_Kapil"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            selected("--system", "bulkLiMgAlZnSn")
        self.metadata.write_text("{}")
        self.assertEqual(len(selected("--ref-root", str(self.root))), 14)
        self.assertEqual(self.invoke("--system", "bulkAg", "--ref-root", str(self.root)), 2)
        self.assertFalse(self.output.exists())

    def test_generated_quick_and_acceleration_contract(self):
        self.assertEqual(self.invoke("--quick", "--accelerated"), 2)
        self.loader = self.root / "loader.py"
        self.loader.write_text(
            "from ase.calculators.emt import EMT\n"
            "def load(*, accelerated, device):\n"
            "    assert accelerated and device == 'cpu'\n"
            "    return EMT()\n")
        self.loader = f"{self.loader}:load"
        options = ["--quick", "--accelerated"]
        self.assertEqual(self.invoke(*options), 0)
        record, = records(self.output / "per_system_metrics.csv")
        self.assertEqual((record["n_steps"], record["n_frames"], record["natoms"]), ("10", "11", "32"))
        self.assertEqual(record["rdf_error_pct"], "")
        self.assertEqual(record["mode"], "accelerated")
        self.assertEqual(self.invoke(*options), 2)
        self.assertEqual(self.invoke(*options, "--resume"), 0)
        with (self.root / "loader.py").open("a") as f:
            f.write("# changed loader\n")
        self.assertEqual(self.invoke(*options, "--resume"), 2)

    def test_resume_rejects_a_different_runtime_device(self):
        self.assertEqual(self.invoke("--quick"), 0)
        manifest = self.output / "run.json"
        self.assertEqual(json.loads(manifest.read_text())["runtime_device"], "cpu")
        with patch.object(Adapter, "runtime_device", "cuda:0"):
            self.assertEqual(self.invoke("--quick", "--resume"), 2)
        self.assertEqual(json.loads(manifest.read_text())["runtime_device"], "cpu")

    def test_all_and_resume(self):
        self.reference(("Ag", "Cu"))
        self.assertEqual(self.invoke(), 0)
        summary, = records(self.output / "summary.csv")
        rows = records(self.output / "per_system_metrics.csv")
        self.assertEqual([r["natoms"] for r in rows], ["32", "48"])
        expected = sum(float(r["seconds_per_step"]) * 1e6 / int(r["natoms"]) for r in rows) / 2
        self.assertAlmostEqual(float(summary["mean_us_per_step_per_atom"]), expected)
        self.assertLess(float(summary["mean_force_rmse_ev_angstrom"]), 1e-6)
        self.assertLess(float(summary["mean_energy_rmse_ev_atom"]), 1e-6)
        self.assertTrue(0 <= float(summary["combined_error_pct"]) <= 100)
        self.assertFalse(records(self.output / "failed_runs.csv"))
        folder = self.output / "metrics/bulkAg_test"
        rdf, vdos = folder / "rdf_model.csv", folder / "vdos_model.csv"
        original = vdos.stat().st_mtime_ns
        rdf.write_text("broken")
        with patch.object(Adapter, "run_md", side_effect=AssertionError("MD should be reused")):
            self.assertEqual(self.invoke("--resume"), 0)
        self.assertNotEqual(rdf.read_text(), "broken")
        self.assertEqual(vdos.stat().st_mtime_ns, original)
        trajectory = next((self.output / "trajectories/bulkAg_test").glob("*.h5"))
        trajectory.write_bytes(b"interrupted")
        with patch.object(Adapter, "run_md", side_effect=MDIntegrationError("failed")):
            self.assertEqual(self.invoke("--resume"), 1)
        self.assertFalse(rdf.exists() or vdos.exists() or (folder / "pressure_model.csv").exists())
        failed = records(self.output / "per_system_metrics.csv")[0]
        self.assertEqual(failed["pressure_status"], "penalty")
        self.assertEqual(float(failed["pressure_error_pct"]), 100)
        self.assertFalse(failed["pressure_mae_gpa"])
        self.assertEqual(self.invoke("--resume"), 0)
        self.assertGreater(trajectory.stat().st_size, 100)
        self.assertNotEqual(vdos.stat().st_mtime_ns, original)
        self.assertEqual(self.invoke("--resume", "--metrics", "pressure"), 2)

    def test_absolute_reference_is_used_by_all_stages(self):
        self.reference()
        actual = self.root / "selected"
        actual.mkdir()
        # An explicit file must win even when <system>/traj.extxyz also exists.
        write(actual / "traj.extxyz", bulk("Cu", cubic=True).repeat((2, 2, 3)))
        settings = json.loads(self.metadata.read_text())
        settings["bulkAg_test"]["initfile_path"] = str(actual / "traj.extxyz")
        self.metadata.write_text(json.dumps(settings))
        self.assertEqual(self.invoke("--quick"), 0)
        row, = records(self.output / "per_system_metrics.csv")
        self.assertEqual(row["natoms"], "48")
        self.assertEqual(row["n_steps"], "10")

    def test_static_only(self):
        self.reference()
        self.assertEqual(self.invoke("--metrics", "energy-force"), 0)
        self.assertFalse((self.output / "trajectories").exists())
        summary, = records(self.output / "summary.csv")
        self.assertEqual(summary["n_energy_rmse_ev_atom"], "1")
        self.assertFalse(summary["combined_error_pct"])

    def test_pressure_optional_or_required(self):
        self.reference()
        self.loader = self.root / "plain.py"
        self.loader.write_text(
            "from ase.calculators.emt import EMT\n"
            "class Plain(EMT):\n"
            "    implemented_properties = ['energy', 'forces']\n"
            "def make_calculator(): return Plain()\n")
        self.assertEqual(self.invoke(), 0)
        row, = records(self.output / "per_system_metrics.csv")
        self.assertEqual(row["pressure_status"], "unsupported")
        self.assertFalse(row["pressure_error_pct"])
        self.assertEqual(self.invoke("--metrics", "pressure", "--output-dir", str(self.root / "strict")), 1)
        failure, = records(self.root / "strict/failed_runs.csv")
        self.assertEqual(failure["stage"], "pressure")
        retry = self.root / "failed"
        with patch.object(Adapter, "run_md", side_effect=UnstableTrajectory("too hot")):
            self.assertEqual(self.invoke("--metrics", "pressure", "--output-dir", str(retry)), 1)
        row, = records(retry / "per_system_metrics.csv")
        self.assertEqual(row["status"], "unstable")
        self.assertEqual(row["pressure_status"], "unsupported")

    def test_penalties_and_retry(self):
        self.reference(("Ag", "Cu"), stress=False)
        with patch.object(Adapter, "run_md", side_effect=[MDIntegrationError("failed"),
                                                        UnstableTrajectory("too hot")]):
            self.assertEqual(self.invoke(), 1)
        rows = records(self.output / "per_system_metrics.csv")
        self.assertEqual([r["status"] for r in rows], ["failed_md", "unstable"])
        for row in rows:
            self.assertEqual(float(row["rdf_error_pct"]), 100)
            self.assertEqual(float(row["vdos_error_pct"]), 100)
            self.assertFalse(row["pressure_error_pct"] or row["us_per_step_per_atom"])
            self.assertFalse(row["energy_rmse_ev_atom"] or row["force_rmse_ev_angstrom"])
        self.assertEqual(self.invoke("--resume"), 0)
        self.assertFalse(records(self.output / "failed_runs.csv"))

    def test_scoring_error_does_not_penalise_md(self):
        self.reference()
        with patch("custom_model_evaluation.observables.rdf", side_effect=ValueError("bad frame")):
            self.assertEqual(self.invoke("--metrics", "rdf", "vdos"), 1)
        row, = records(self.output / "per_system_metrics.csv")
        self.assertEqual(row["status"], "error")
        self.assertFalse(row["rdf_error_pct"] or row["energy_rmse_ev_atom"])
        self.assertTrue(row["vdos_error_pct"] and row["us_per_step_per_atom"])

    @unittest.skipUnless(find_spec("torch_sim"), "Requires TorchSim")
    def test_torchsim(self):
        self.reference()
        self.loader = EXAMPLES / "torchsim_lj.py"
        self.assertEqual(self.invoke("--backend", "torchsim", "--dtype", "float64", "--system", "bulkAg"), 0)
        row, = records(self.output / "per_system_metrics.csv")
        self.assertEqual(row["pressure_status"], "ok")
        self.assertTrue(row["force_rmse_ev_angstrom"] and row["vdos_error_pct"])
