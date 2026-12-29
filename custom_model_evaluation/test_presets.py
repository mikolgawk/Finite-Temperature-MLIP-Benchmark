"""Exercise the shortcut CLI without importing any ML packages or fetching weights."""

from contextlib import redirect_stderr
import hashlib
from importlib.metadata import PackageNotFoundError
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ase.calculators.emt import EMT

from . import presets
from .cli import main, parse_args
from .model_adapter import Adapter


class PresetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.checkpoint = self.root / "local weights.model"
        self.checkpoint.write_bytes(b"first")
        self.out = self.root / "result"

    def test_catalog_needs_no_installed_packages(self):
        script = Path(__file__).resolve().parents[1] / "benchmark.py"
        listing = subprocess.check_output([sys.executable, "-S", str(script), "--list-models"], text=True)
        for name, (family, _) in presets.PRESETS.items():
            with self.subTest(name=name):
                self.assertIn(name + " ", listing)
                self.assertIn(presets.PACKAGES[family], listing)
                args = ["--model", name, "--quick"]
                if name in ("mace", "mattersim"):
                    args += ["--checkpoint", str(self.checkpoint)]
                parsed = parse_args(args)
                self.assertEqual(parsed.device, "cpu")
                self.assertEqual(parsed.backend, "ase")
                self.assertEqual(parsed.output_dir.name, parsed.name + "-quick")
                model = Adapter(parsed)
                self.assertTrue(callable(model.factory))
                self.assertTrue(callable(model.stress_factory))

    def test_pretrained_quick_and_resume(self):
        package = {"package": "chgnet", "version": "0.4.2"}
        self.enterContext(patch.object(presets, "package_info", return_value=package))
        self.enterContext(patch("custom_model_evaluation.presets.chgnet.make_calculator", return_value=EMT()))
        args = ["--model", "chgnet", "--quick", "--output-dir", str(self.out)]
        self.assertEqual(main(args), 0)
        manifest = json.loads((self.out / "run.json").read_text())
        self.assertEqual(manifest["model"], "chgnet")
        self.assertEqual(manifest["preset"]["package"], package["package"])
        with patch.object(Adapter, "run_md", side_effect=AssertionError("repeated MD")):
            self.assertEqual(main(args + ["--resume"]), 0)

    def test_ambiguous_or_unsupported_options_fail_early(self):
        weight = ["--checkpoint", str(self.checkpoint)]
        cases = [
            ["--list-models", "--download-data"], ["--list-models", "--model", "chgnet"],
            ["--model", "mace"], ["--model", "mattersim"],
            ["--model", "mace-mp-0", *weight], ["--model", "chgnet", "--head", "foo"],
            ["--model", "test.py", "--name", "test", *weight],
            ["--model", "mace", "--checkpoint", str(self.root)],
            ["--model", "chgnet", "--checkpoint", str(self.root / "missing")],
            ["--model", "orb-v2", "--backend", "torchsim"],
            ["--model", "chgnet", "--accelerated"],
        ]
        for args in cases:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                parse_args(args)
            self.assertEqual(err.exception.code, 2)

    def test_missing_optional_dependency_precedes_reference_download(self):
        error = io.StringIO()
        with patch.object(presets.metadata, "version", side_effect=PackageNotFoundError), \
                patch("custom_model_evaluation.download.download_data") as download, redirect_stderr(error):
            code = main(["--model", "mace-mp-0", "--system", "bulkAg", "--download-data"])
        self.assertEqual(code, 2)
        self.assertIn("mace-torch==0.3.16", error.getvalue())
        download.assert_not_called()

    def test_local_head_and_file_identity_survive_resume(self):
        # Preserve length and mtime, changing only the bytes after the first read.
        prefix = bytes(1024 * 1024)
        self.checkpoint.write_bytes(prefix + b"first")
        calls = []

        def factory(*, preset, device, compute_stress, checkpoint, head):
            calls.append((preset, device, compute_stress, checkpoint, head))
            return EMT()

        args = ["--model", "mace", "--name", "training-v3", "--checkpoint", str(self.checkpoint),
                "--head", "fine-tuned", "--quick", "--output-dir", str(self.out)]
        self.enterContext(patch("custom_model_evaluation.presets.mace.make_calculator", factory))
        package = {"package": "mace-torch", "version": "0.3.16"}
        self.enterContext(patch.object(presets, "package_info", return_value=package))
        model = Adapter(parse_args(args))
        model.pressure_model
        self.assertEqual(calls, [("mace", "cpu", stress, self.checkpoint.resolve(), "fine-tuned")
                                 for stress in (False, True)])
        self.assertEqual(main(args), 0)
        saved = (self.out / "run.json").read_bytes()
        info = json.loads(saved)
        self.assertEqual(info["model"], "training-v3")
        self.assertEqual(info["preset"]["head"], "fine-tuned")
        self.assertEqual(info["preset"]["checkpoint_sha256"], hashlib.sha256(prefix + b"first").hexdigest())
        with patch.object(Adapter, "run_md", side_effect=AssertionError("repeated MD")):
            self.assertEqual(main(args + ["--resume"]), 0)
            self.assertEqual(main(args + ["--resume", "--head", "other"]), 2)
            package["version"] = "other"
            self.assertEqual(main(args + ["--resume"]), 2)
            package["version"] = "0.3.16"
            stamp = self.checkpoint.stat().st_mtime_ns
            self.checkpoint.write_bytes(prefix + b"later")
            os.utime(self.checkpoint, ns=(stamp, stamp))
            self.assertEqual(main(args + ["--resume"]), 2)
        self.assertEqual((self.out / "run.json").read_bytes(), saved)

    def test_chgnet_uses_force_only_md_and_same_weights_for_stress(self):
        class Calculator:
            def __init__(self, model, **kwargs):
                self.model = model

            def calculate(self, **kwargs):
                self.task = kwargs["task"]

        from .presets.chgnet import make_calculator
        weights = Mock()
        modules = {"chgnet.model.dynamics": SimpleNamespace(CHGNetCalculator=Calculator),
                   "chgnet.model.model": SimpleNamespace(CHGNet=weights)}
        with patch.dict(sys.modules, modules):
            model = make_calculator(preset="chgnet")
            weights.load.assert_called_once_with(model_name="0.3.0", use_device="cpu")
            model.calculate()
            self.assertEqual(model.task, "ef")
            self.assertNotIn("stress", model.implemented_properties)
            for stress in (False, True):
                calc = make_calculator(preset="chgnet", checkpoint=self.checkpoint, compute_stress=stress)
                self.assertIs(calc.model, weights.from_file.return_value)
                self.assertEqual(type(calc) is Calculator, stress)
            self.assertEqual(weights.from_file.call_count, 2)
            weights.from_file.assert_called_with(str(self.checkpoint))
