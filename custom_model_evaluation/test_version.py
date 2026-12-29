"""Check the release identity and compatibility with existing run manifests."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import __version__, cli
from .model_adapter import Adapter


ROOT = Path(__file__).resolve().parents[1]


class VersionTests(unittest.TestCase):
    def test_version_without_installed_packages(self):
        output = subprocess.check_output(
            [sys.executable, "-S", str(ROOT / "benchmark.py"), "--version"], text=True
        )
        self.assertEqual(output.strip(), f"Dyna-Mat {__version__}")

    def test_citation_and_changelog_match_software_version(self):
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{__version__}"', citation.splitlines())
        changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"## {__version__}", changes.splitlines())

    def test_run_records_release_without_changing_resume_identity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        args = ["--model", "ase.calculators.lj:LennardJones", "--name", "test",
                "--quick", "--output-dir", str(root)]
        self.assertEqual(cli.main(args), 0)
        path = root / "run.json"
        manifest = json.loads(path.read_text())
        self.assertEqual(manifest["version"], 1)  # File format, independent of the software release.
        self.assertEqual(manifest["software_version"], __version__)

        with patch.object(Adapter, "run_md", side_effect=AssertionError("repeated MD")):
            for original in ("0.9.0", None):
                with self.subTest(original=original):
                    if original is None:
                        manifest.pop("software_version")
                    else:
                        manifest["software_version"] = original
                    saved = json.dumps(manifest)
                    path.write_text(saved)
                    log = io.StringIO()
                    with redirect_stderr(log):
                        self.assertEqual(cli.main([*args, "--resume"]), 0)
                    if original:
                        self.assertIn(f"Dyna-Mat {original}", log.getvalue())
                    self.assertEqual(path.read_text(), saved)
