"""Offline tests for automatic environment setup. No uv, weights or ML packages needed."""

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import auto_env, cli, presets


class AutoEnvTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "envs with spaces"
        self.enterContext(patch.dict(os.environ, DYNAMAT_ENV_DIR=str(self.root)))
        os.environ.pop("_DYNAMAT_WORKER", None)

    def test_plans_share_only_compatible_environments(self):
        plans = {}
        for name, (family, _) in presets.PRESETS.items():
            path, spec = auto_env.environment(name, "cpu")
            self.assertEqual(path.parent, self.root)
            self.assertEqual(path, plans.setdefault(family, path))
            self.assertIn(presets.PACKAGES[family], spec["requirements"])
            self.assertIn("ase==3.27.0", spec["requirements"])
            self.assertIn("torch==2.8.0", spec["requirements"])
        self.assertEqual(len(set(plans.values())), len(plans))
        gpu, spec = auto_env.environment("mattersim", "cuda:1")
        self.assertEqual(gpu, auto_env.environment("mattersim-v1-5m", "cuda")[0])
        self.assertEqual(spec["backend"], "cu128")
        self.assertTrue({"torchaudio==2.8.0", "torchvision==0.23.0"} <= set(spec["requirements"]))
        self.assertNotIn(gpu, plans.values())
        with patch.dict(presets.PACKAGES, mace="mace-torch==0.4.0"):
            self.assertNotEqual(auto_env.environment("mace", "cpu")[0], plans["mace"])
        with self.assertRaises(ValueError):
            auto_env.environment("chgnet", "cuda:-1")

    def test_invalid_commands_do_not_install_packages(self):
        for options in (["--list-models"], ["--list-systems"], ["--download-data"],
                        ["--model", "custom.py", "--name", "user"], ["--model", "mace"],
                        ["--model", "chgnet", "--backend", "torchsim"]):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(["--auto-env", *options])
        with patch.object(auto_env, "launch") as launch:
            self.assertFalse(cli.parse_args(["--model", "chgnet", "--quick"]).auto_env)
            self.assertEqual(cli.main(["--list-models"]), 0)
            launch.assert_not_called()

    def test_forwarding_is_isolated_and_precedes_data_or_model_setup(self):
        checkpoint = self.root.parent / "test weights.model"
        checkpoint.write_bytes(b"test")
        argv = ["--model", "mace", "--auto-env", "--checkpoint", str(checkpoint),
                "--head", "finetune", "--system", "bulkAg", "--download-data",
                "--compare", "--output-dir", "a b", "--resume"]
        target, _ = auto_env.environment("mace", "cpu")
        python = target / "bin/python"
        with patch.dict(os.environ, VIRTUAL_ENV="caller", PYTHONPATH="caller", UV_OVERRIDE="caller",
                        UV_EXCLUDE="caller", UV_SYSTEM_PYTHON="true", CUDA_VISIBLE_DEVICES="1"), \
                patch.object(auto_env, "prepare", return_value=python) as prepare, \
                patch.object(auto_env.subprocess, "run", return_value=Mock(returncode=1)) as worker, \
                patch.object(presets, "package_info") as package, \
                patch("custom_model_evaluation.download.download_data") as download:
            self.assertEqual(cli.main(argv), 1)
            self.assertEqual(os.environ["VIRTUAL_ENV"], "caller")
        package.assert_not_called()
        download.assert_not_called()
        self.assertEqual(prepare.call_args.args[0], target)
        self.assertEqual(worker.call_args.args[0], [str(python), str(auto_env.SCRIPT), *argv])
        env = worker.call_args.kwargs["env"]
        self.assertEqual(env["VIRTUAL_ENV"], str(target))
        self.assertEqual(env["PATH"].split(os.pathsep)[0], str(python.parent))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        for name in ("PYTHONPATH", "UV_OVERRIDE", "UV_EXCLUDE", "UV_SYSTEM_PYTHON"):
            self.assertNotIn(name, env)

    def test_worker_records_versions_and_does_not_launch_recursively(self):
        argv = ["--auto-env", "--model", "chgnet", "--quick"]
        args = cli.parse_args(argv)
        directory, _ = auto_env.environment("chgnet", "cpu")
        with patch.dict(os.environ, _DYNAMAT_WORKER=str(directory)), patch.object(sys, "prefix", str(directory)), \
                patch.object(auto_env, "prepare") as prepare, \
                patch.object(auto_env.metadata, "distributions", return_value=[]):
            self.assertIsNone(auto_env.launch(args, argv))
            prepare.assert_not_called()
            self.assertEqual(args.environment["backend"], "cpu")
            self.assertNotIn("_DYNAMAT_WORKER", os.environ)
        with patch.dict(os.environ, _DYNAMAT_WORKER=str(directory)), self.assertRaises(RuntimeError):
            auto_env.launch(args, argv)

    @unittest.skipUnless(os.name == "posix", "Linux/WSL launcher")
    def test_cache_reuse_and_failed_repair(self):
        path, spec = auto_env.environment("chgnet", "cpu")
        python = path / "bin/python"

        def run(command, **kwargs):
            if command[1] == "venv":
                python.parent.mkdir(exist_ok=True)
                python.touch()
                (path / "pyvenv.cfg").touch()
            elif command[2] == "install":
                self.assertIn(str(python), command)
                self.assertIn("chgnet==0.4.2", command)
                self.assertEqual(command[command.index("--torch-backend") + 1], "cpu")
                if fail:
                    raise subprocess.CalledProcessError(1, command)

        fail = False
        with patch.object(auto_env.shutil, "which", return_value="/bin/uv"), \
                patch.object(auto_env.subprocess, "run", side_effect=run) as invoke:
            self.assertEqual(auto_env.prepare(path, spec, {}), python)
            invoke.reset_mock()
            self.assertEqual(auto_env.prepare(path, spec, {}), python)
            invoke.assert_not_called()
            fail = True
            python.unlink()
            with self.assertRaisesRegex(RuntimeError, "retry"):
                auto_env.prepare(path, spec, {})
            self.assertFalse((path / ".dyna-mat-ready").exists())
            fail = False
            self.assertEqual(auto_env.prepare(path, spec, {}), python)
            self.assertTrue((path / ".dyna-mat-ready").exists())

    @unittest.skipUnless(os.name == "posix", "Linux/WSL launcher")
    def test_missing_uv_and_unmanaged_directory(self):
        path, spec = auto_env.environment("chgnet", "cpu")
        with patch.object(auto_env.shutil, "which", return_value=None), \
                patch.object(auto_env.subprocess, "run") as invoke:
            with self.assertRaisesRegex(RuntimeError, "Install uv"):
                auto_env.prepare(path, spec, {})
            path.mkdir()
            (path / "user-file").write_text("keep")
            with self.assertRaisesRegex(ValueError, "Unrecognized environment"):
                auto_env.prepare(path, spec, {})
            self.assertEqual((path / "user-file").read_text(), "keep")
            invoke.assert_not_called()
