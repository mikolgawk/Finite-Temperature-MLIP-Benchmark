"""Exercise the first-frame CLI without a network or trained weights."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write

from .cli import main, parse_args
from .download import PUBLIC_DIRECTORY
from .model_adapter import Adapter

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "no-results"
        self.catalog = {}
        self.add("silver")

    def add(self, name, atoms=None):
        path = self.root / name / "traj.extxyz"
        path.parent.mkdir()
        if atoms is None:
            atoms = bulk("Ag", cubic=True).repeat((2, 2, 2))
        atoms.calc = EMT()
        atoms.get_forces()
        write(path, atoms)
        self.catalog[name] = dict(initfile_path=f"{name}/traj.extxyz", temperature=600, timestep=1,
                                  trajectory_length_ps=0.01, n_frames=10, thermostat_type="Nose-Hoover",
                                  thermostat_coupling_constant=40, stress_print_stride=1)
        return path

    def invoke(self, *options, model="ase.calculators.emt:EMT"):
        meta = self.root / "md_metadata.json"
        meta.write_text(json.dumps(self.catalog))
        log = StringIO()
        with redirect_stdout(log), redirect_stderr(log), patch.object(Adapter, "run_md") as md:
            rc = main(["--check", "--model", str(model), "--metadata", str(meta),
                       "--output-dir", str(self.out), *options])
            md.assert_not_called()
        self.assertFalse(self.out.exists())
        self.text = log.getvalue()
        return rc

    def test_check_is_independent_of_quick_and_scoring(self):
        for option in ("--quick", "--resume", "--compare", "--list-models", "--list-systems"):
            with self.subTest(option=option), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(["--model", "chgnet", "--check", option])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--check", "--download-data"])
        args = parse_args(["--check", "--model", "chgnet", "--auto-env", "--download-data"])
        self.assertTrue(args.auto_env and args.download_data and args.check)

    def test_unnamed_loader_check_never_integrates(self):
        loader = self.root / "calculator.py"
        loader.write_text("from ase.calculators.lj import LennardJones as make_calculator\n")
        self.assertEqual(self.invoke(model=loader), 0, self.text)
        self.assertIn(loader.name, self.text)
        self.assertIn("1/1 systems ready", self.text)
        self.assertIn("E/F ms", self.text)
        self.assertRegex(self.text, r"silver\s+local\s+32\s+Ag\s+OK\s+OK\s+OK\s+\d+\.\d+\s+OK")

    def test_missing_empty_unsupported_and_ready_together(self):
        self.add("missing").unlink()
        self.add("empty").write_bytes(b"")
        unsupported = self.add("silicon")
        write(unsupported, bulk("Si", cubic=True))
        self.add("last")
        self.assertEqual(self.invoke("--metrics", "rdf"), 1)
        self.assertIn("Missing reference", self.text)
        self.assertIn("Empty reference", self.text)
        self.assertIn("Si", self.text)
        self.assertIn("2/5 systems ready", self.text)
        self.assertEqual(self.invoke("--system", "last", "--metrics", "timing"), 0)

    def test_pressure_excluded_optional_or_required(self):
        loader = self.root / "plain.py"
        loader.write_text("from ase.calculators.emt import EMT\n"
                          "class Plain(EMT):\n"
                          "    implemented_properties = ['energy', 'forces']\n"
                          "def make_calculator(): return Plain()\n")
        self.assertEqual(self.invoke(model=loader), 0)
        self.assertIn("unsupported", self.text)
        self.assertEqual(self.invoke("--metrics", "pressure", model=loader), 1)
        self.assertIn("Pressure requires stress", self.text)
        self.catalog["silver"]["stress_print_stride"] = None
        self.assertEqual(self.invoke("--metrics", "pressure", model=loader), 0)
        self.assertIn("excluded", self.text)

    def test_invalid_stress_and_public_labels(self):
        self.catalog["silver"]["public_reference"] = True
        self.assertEqual(self.invoke(), 0)
        self.assertIn("skipped", self.text)
        self.assertEqual(self.invoke("--metrics", "energy-force"), 1)
        self.assertIn("label", self.text)
        with patch.object(Adapter, "stress", return_value=[float("nan")] * 6):
            self.assertEqual(self.invoke("--metrics", "pressure"), 1)
            self.assertIn("invalid stress", self.text)
            self.assertEqual(self.invoke("--metrics", "vdos"), 0)

    def test_hydrogen_checks_isolated_prediction_outside_timing(self):
        self.add("H_test", Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.75]], cell=[8] * 3, pbc=True))
        self.assertEqual(self.invoke("--system", "H", "--metrics", "energy-force"), 0, self.text)
        with patch.object(Adapter, "predict", side_effect=ValueError("isolated atom unsupported")) as predict:
            self.assertEqual(self.invoke("--system", "H"), 1)
            predict.assert_called_once()
            self.assertEqual(predict.call_args.args[0].get_chemical_symbols(), ["H"])
            self.assertIn("Isolated-atom correction failed", self.text)
            self.assertIn("isolated atom unsupported", self.text)
            self.assertIn("0/1 systems ready", self.text)
            self.assertEqual(self.invoke("--system", "H", "--metrics", "rdf", "vdos"), 0)
            self.assertEqual(self.invoke("--system", "silver"), 0)
            predict.assert_called_once()

    def test_crystal_checks_correction_files_only_for_labelled_rmse(self):
        self.add("naphthalene_295K_Sharma_S", bulk("C", cubic=True))
        self.assertEqual(self.invoke("--system", "naphthalene", "--metrics", "energy-force"), 1)
        self.assertIn("isolated_atom_C.extxyz", self.text)
        self.catalog["naphthalene_295K_Sharma_S"]["public_reference"] = True
        self.assertEqual(self.invoke("--system", "naphthalene"), 0, self.text)
        self.assertIn("skipped", self.text)

    def test_unverified_cache_does_not_hide_valid_system(self):
        self.add("broken").unlink()
        path = self.root / PUBLIC_DIRECTORY / "broken" / "public.extxyz"
        path.parent.mkdir(parents=True)
        path.write_text("no receipt")
        self.assertEqual(self.invoke(), 1)
        self.assertIn("Missing verification record", self.text)
        self.assertIn("1/2 systems ready", self.text)

    @unittest.skipUnless(find_spec("torch_sim"), "TorchSim not installed")
    def test_torchsim_pressure(self):
        self.assertEqual(self.invoke("--backend", "torchsim", "--device", "cpu",
                                     model=EXAMPLES / "torchsim_lj.py"), 0, self.text)
        self.assertIn("torchsim, cpu", self.text)
        self.assertIn("1/1 systems ready", self.text)
