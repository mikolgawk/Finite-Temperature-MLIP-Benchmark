"""Offline end-to-end checks for the CLI's --download-data routes."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import download
from .cli import main


KEY = "bulkAg_test"
MISSING = "H_1050K_Rupp_QE"
XYZ = (b'1\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3\nAg 0 0 0\n')
ARCHIVE = b"synthetic archive"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def response(data=ARCHIVE, url="https://example.org/public.h5"):
    stream = BytesIO(data)
    stream.geturl = lambda: url
    return stream


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root, self.mirror = base / "destination", base / "mirror"
        self.target = self.root / KEY / "traj.extxyz"
        self.public = self.root / download.PUBLIC_DIRECTORY / KEY / "public.extxyz"
        self.meta = base / "md_metadata.json"
        values = {key: dict(initfile_path=f"{key}/traj.extxyz", n_frames=1, natoms=1)
                  for key in (KEY, MISSING)}
        self.meta.write_text(json.dumps(values))
        self.args = ["--metadata", str(self.meta), "--ref-root", str(self.root)]
        for ctx in (patch.multiple(download, PUBLIC_BYTES=len(ARCHIVE), PUBLIC_SHA256=digest(ARCHIVE)),
                    patch("custom_model_evaluation.reference_validation._paper_sizes", return_value={})):
            ctx.start()
            self.addCleanup(ctx.stop)
        network = patch.object(download, "urlopen")
        self.fetch = network.start()
        self.addCleanup(network.stop)
        self.fetch.return_value = response()

    def command(self, *args):
        self.log = StringIO()
        with redirect_stderr(self.log), redirect_stdout(self.log):
            return main([*self.args, *args])

    def test_original_folder_checks_existing_files_without_overwriting(self):
        path = self.mirror / KEY / "traj.extxyz"
        path.parent.mkdir(parents=True)
        args = ("--download-data", "--system", "bulkAg", "--data-source", str(self.mirror))
        path.write_bytes(b"<html>login</html>")
        self.assertEqual(self.command(*args), 2)
        self.assertFalse(self.target.exists())
        path.write_bytes(XYZ)
        self.assertEqual(self.command(*args), 0)
        self.assertEqual(self.target.read_bytes(), XYZ)
        self.target.write_bytes(b"local edits")
        self.assertEqual(self.command(*args), 2)
        self.assertEqual(self.target.read_bytes(), b"local edits")
        self.fetch.assert_not_called()

    def test_zip_installs_verified_prefix_only(self):
        settings = json.loads(self.meta.read_text())
        settings[KEY].update(source_n_frames=2, reference_sha256=digest(XYZ),
                             vdos_reference_sha256=digest(XYZ * 2))
        self.meta.write_text(json.dumps(settings))
        archive = self.mirror.with_suffix(".zip")
        with ZipFile(archive, "w") as f:
            f.writestr(f"release/{KEY}/traj.extxyz", XYZ * 2)
        self.assertEqual(self.command("--download-data", "--data-source", str(archive),
                                      "--system", KEY), 0)
        self.assertEqual(self.target.read_bytes(), XYZ)
        self.fetch.assert_not_called()

    @patch("custom_model_evaluation.public_reference.write_public_reference")
    def test_public_download_cache_and_corruption(self, convert):
        def write(archive, staged, name, settings):
            self.assertEqual(archive.read_bytes(), ARCHIVE)
            self.assertEqual(name, KEY)
            staged.write_bytes(XYZ)

        convert.side_effect = write
        # Default selection skips the known unavailable system.
        self.assertEqual(self.command("--download-data"), 0, self.log.getvalue())
        self.assertEqual(self.public.read_bytes(), XYZ)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.command("--download-data", "--system", KEY), 0)
        self.assertEqual(self.command("--list-systems", "--system", KEY), 0)
        self.assertIn("PUBLIC", self.log.getvalue())
        self.assertEqual(self.command("--model", "unused.py", "--name", "test",
                                      "--system", KEY, "--metrics", "rmse"), 2)
        self.assertIn("label", self.log.getvalue().lower())
        settings = json.loads(self.meta.read_text())
        settings[KEY]["temperature"] = 999
        self.meta.write_text(json.dumps(settings))
        self.assertEqual(self.command("--download-data", "--system", KEY), 2)
        self.assertIn("settings differ", self.log.getvalue())
        settings[KEY].pop("temperature")
        self.meta.write_text(json.dumps(settings))
        (self.root / download.PUBLIC_DIRECTORY / "dynamat-72655123.h5").unlink()
        self.assertEqual(self.command("--download-data", "--system", KEY), 0)
        corrupted = XYZ.replace(b"Ag", b"Cu")
        self.public.write_bytes(corrupted)
        self.assertEqual(self.command("--download-data", "--system", KEY), 2)
        self.assertEqual(self.public.read_bytes(), corrupted)
        self.fetch.assert_called_once()
        convert.assert_called_once()

    def test_bad_archive_is_not_published(self):
        for stream in (response(b"short"), response(b"x" * len(ARCHIVE)),
                       response(ARCHIVE + b"x"), response(url="http://example.org/file")):
            with self.subTest(stream=stream):
                self.fetch.return_value = stream
                self.assertEqual(self.command("--download-data", "--system", KEY), 2)
                self.assertFalse(any(p.is_file() for p in self.root.rglob("*")))

    def test_check_reports_all_explicit_systems_on_partial_download(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(XYZ)
        self.assertEqual(self.command("--check", "--model", "emt", "--metrics", "timing",
                                      "--download-data", "--system", KEY, MISSING), 1)
        self.assertIn("1/2 systems ready", self.log.getvalue())
        self.assertIn("absent from the public release", self.log.getvalue())
        self.fetch.assert_not_called()

    def test_explicitly_missing_system_does_not_fetch(self):
        self.assertEqual(self.command("--download-data", "--system", MISSING), 2)
        self.assertIn(MISSING, self.log.getvalue())
        self.fetch.assert_not_called()
