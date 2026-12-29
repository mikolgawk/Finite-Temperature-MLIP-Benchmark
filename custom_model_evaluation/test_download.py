"""Offline end-to-end checks for the CLI's --download-data routes."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import download
from .cli import main, parse_args, select_inputs


KEY = "bulkAg_test"
MISSING = "H_1050K_Rupp_QE"
XYZ = (b'1\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3\nAg 0 0 0\n')
ARCHIVE = b"synthetic archive"
V2 = b"synthetic v2 archive"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def response(data=V2, url="https://example.org/public.h5"):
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
        self.public = download.ZENODO.xyz(self.root, KEY)
        self.legacy = download.MATBENCH.xyz(self.root, KEY)
        self.meta = base / "md_metadata.json"
        values = {key: dict(initfile_path=f"{key}/traj.extxyz", n_frames=1, natoms=1)
                  for key in (KEY, MISSING)}
        self.meta.write_text(json.dumps(values))
        self.args = ["--metadata", str(self.meta), "--ref-root", str(self.root)]
        zenodo = replace(download.ZENODO, size=len(V2), sha256=digest(V2))
        matbench = replace(download.MATBENCH, size=len(ARCHIVE), sha256=digest(ARCHIVE))
        for ctx in (patch.multiple(download, ZENODO=zenodo, MATBENCH=matbench),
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
            self.assertEqual(archive.read_bytes(), V2)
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
        self.assertEqual(self.fetch.call_args.args[0].full_url,
                         "https://zenodo.org/api/records/25730319/files/dynamat-v2.h5/content")
        (self.root / download.PUBLIC_DIRECTORY / download.ZENODO.cache).unlink()
        self.assertEqual(self.command("--download-data", "--system", KEY), 0)
        corrupted = XYZ.replace(b"Ag", b"Cu")
        self.public.write_bytes(corrupted)
        self.assertEqual(self.command("--download-data", "--system", KEY), 2)
        self.assertEqual(self.public.read_bytes(), corrupted)
        self.fetch.assert_called_once()
        convert.assert_called_once()

    def test_public_metadata_alone_does_not_make_a_reference_ready(self):
        catalog = json.loads(self.meta.read_text())
        catalog[KEY]["public_reference"] = True
        self.meta.write_text(json.dumps(catalog))
        self.assertEqual(self.command("--list-systems", "--system", KEY), 0)
        self.assertIn("MISSING", self.log.getvalue())

    @patch("custom_model_evaluation.public_reference.write_public_reference")
    def test_local_v2_selection_receipts_and_cached_verification(self, convert):
        archive = self.mirror.with_suffix(".h5")
        archive.write_bytes(V2)
        args = ("--download-data", "--data-source", str(archive))
        crystal = "anthracene_293K_Sharma_S"
        catalog = json.loads(self.meta.read_text())
        for key in (*download.MATBENCH_UNAVAILABLE, crystal):
            catalog[key] = dict(catalog[KEY], initfile_path=f"{key}/traj.extxyz")
        self.meta.write_text(json.dumps(catalog))

        def write(source, staged, name, settings):
            self.assertEqual(source, archive)
            staged.write_bytes(XYZ)

        convert.side_effect = write
        self.assertEqual(self.command(*args, "--include-molecular-crystals"), 0, self.log.getvalue())
        self.assertEqual({call.args[2] for call in convert.call_args_list},
                         {KEY, "Pt111w24H2O_380K_Heenen_VASP", "bulkCuAu_500K-Artrith_VASP"})
        self.assertFalse((self.root / download.PUBLIC_DIRECTORY / MISSING).exists())
        self.assertEqual(self.command(*args, "--system", MISSING), 2)
        self.assertIn("absent from the public release", self.log.getvalue())
        self.assertEqual(self.command(*args, "--system", crystal), 2)
        self.assertIn("absent from the v2 archive", self.log.getvalue())
        receipt = self.public.with_suffix(".json")
        record = json.loads(receipt.read_text())
        self.assertEqual(record["archive_sha256"], digest(V2))
        self.assertEqual(self.command("--list-systems"), 0, self.log.getvalue())
        self.assertEqual(self.log.getvalue().count("PUBLIC"), 3)
        self.assertEqual(self.command("--model", "unused.py", "--name", "test",
                                      "--system", "Pt111w24H2O", "--metrics", "rmse"), 2)
        self.assertIn("label", self.log.getvalue().lower())
        self.assertEqual(self.command(*args), 0)
        for invalid in (V2[:-1], b"x" * len(V2)):
            archive.write_bytes(invalid)
            self.assertEqual(self.command(*args), 2)
            self.assertIn("SHA-256 mismatch", self.log.getvalue())
        self.assertEqual(convert.call_count, 3)
        receipt.write_text(json.dumps(dict(record, archive_sha256="0" * 64)))
        self.assertEqual(self.command("--list-systems", "--system", KEY), 2)
        self.fetch.assert_not_called()

    @patch("custom_model_evaluation.public_reference.write_public_reference")
    def test_zenodo_and_matbench_caches_are_independent(self, convert):
        def write(src, staged, name, meta):
            staged.write_bytes(XYZ if src.read_bytes() == V2 else XYZ.replace(b"Ag", b"Cu"))

        convert.side_effect = write
        args = ("--download-data", "--system", KEY)
        self.fetch.side_effect = [response(ARCHIVE), response(V2)]
        for source in ("matbench", "zenodo", "matbench"):
            with self.subTest(source=source):
                argv = [*self.args, *args, "--data-source", source]
                opts = parse_args(argv)
                download.download_data(opts, select_inputs(opts, downloading=True))
                path = select_inputs(opts)[KEY][1]
                self.assertEqual(path, self.legacy if source == "matbench" else self.public)
        self.assertEqual([c.args[0].full_url for c in self.fetch.call_args_list],
                         [download.MATBENCH.url, download.ZENODO.url])
        self.assertEqual(convert.call_count, 2)
        self.assertEqual(self.public.read_bytes(), XYZ)
        self.assertEqual(self.legacy.read_bytes(), XYZ.replace(b"Ag", b"Cu"))
        self.assertEqual(download.public_input(self.root, KEY, {"n_frames": 1})[1], self.public)

    def test_local_v2_rejects_conflicting_original(self):
        archive = self.mirror.with_suffix(".hdf5")
        archive.write_bytes(V2)
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(XYZ)
        self.assertEqual(self.command("--download-data", "--data-source", str(archive), "--system", KEY), 2)
        self.assertIn("take precedence", self.log.getvalue())
        self.assertEqual(self.target.read_bytes(), XYZ)
        self.assertEqual(self.command("--download-data", "--system", KEY), 0)
        self.assertFalse(self.public.exists())
        self.fetch.assert_not_called()

    def test_swapped_archives_are_rejected_in_both_directions(self):
        for source, wrong in [(download.MATBENCH, V2), (download.ZENODO, ARCHIVE)]:
            with self.subTest(source=source.source):
                cache = self.root / download.PUBLIC_DIRECTORY / source.cache
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(wrong)
                self.assertEqual(self.command("--download-data", "--data-source", source.source, "--system", KEY), 2)
                self.assertIn("SHA-256 mismatch", self.log.getvalue())
                self.assertFalse(source.xyz(self.root, KEY).exists())
        self.fetch.assert_not_called()

    def test_matbench_selection_still_excludes_cuau_and_pt_water(self):
        catalog = json.loads(self.meta.read_text())
        for key in download.MATBENCH_UNAVAILABLE:
            catalog[key] = dict(catalog[KEY], initfile_path=f"{key}/traj.extxyz")
        self.meta.write_text(json.dumps(catalog))
        self.assertEqual(self.command("--download-data", "--data-source", "matbench",
                                      "--system", "bulkCuAu", "Pt111w24H2O"), 2)
        self.assertIn("1,105", self.log.getvalue())
        self.assertIn("--data-source zenodo", self.log.getvalue())
        self.fetch.assert_not_called()

    def test_bad_archive_is_not_published(self):
        for stream in (response(b"short"), response(b"x" * len(V2)),
                       response(V2 + b"x"), response(url="http://example.org/file")):
            with self.subTest(stream=stream):
                self.fetch.return_value = stream
                self.assertEqual(self.command("--download-data", "--system", KEY), 2)
                self.assertFalse(any(p.is_file() for p in self.root.rglob("*")))

    def test_check_reports_all_explicit_systems_on_partial_download(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(XYZ)
        self.assertEqual(self.command("--check", "--model", "ase.calculators.lj:LennardJones", "--metrics", "timing",
                                      "--download-data", "--system", KEY, MISSING), 1)
        self.assertIn("1/2 systems ready", self.log.getvalue())
        self.assertIn("absent from the public release", self.log.getvalue())
        self.fetch.assert_not_called()

    def test_explicitly_missing_system_does_not_fetch(self):
        self.assertEqual(self.command("--download-data", "--system", MISSING), 2)
        self.assertIn(MISSING, self.log.getvalue())
        self.fetch.assert_not_called()
