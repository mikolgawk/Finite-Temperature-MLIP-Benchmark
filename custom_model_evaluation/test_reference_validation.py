"""Offline checks for the reference downloader's streaming validator."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from custom_model_evaluation.reference_validation import CONFIG, prepare_reference, verify_reference


FRAME = (b'2\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3:move_mask:L:1:forces:R:3\n'
         b'H 0 1 2 T 0 0.5 0\nO 2.5 3 4 F 0 0 -0.5\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReferenceValidationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "download.part"
        self.output = Path(folder.name) / "traj.extxyz"

    def test_streamed_counts_and_digest(self):
        data = FRAME * 3
        self.path.write_bytes(data)
        settings = {"n_frames": 3}
        report = verify_reference(self.path, "example", settings)
        self.assertEqual(report, dict(sha256=digest(data), frames=3, bytes=len(data),
                                      natoms=2, verification="structure only"))
        settings["reference_sha256"] = digest(data)
        report = verify_reference(self.path, "example", settings)
        self.assertEqual(report["verification"], "SHA-256 matched")
        self.path.write_bytes(data.replace(b"2.5", b"2.6"))
        with self.assertRaisesRegex(ValueError, "reference SHA-256 mismatch"):
            verify_reference(self.path, "example", settings)

    def test_reject_bad_files(self):
        for data, reason in (
            (b"<html>Please sign in</html>", "atom count"),
            (b"2\nComment\nH 0 0 0\nH 1 0 0\n", "Properties"),
            (FRAME[:-5], "columns"),
            (FRAME.replace(b"2.5", b"nan"), "non-finite"),
            (FRAME.replace(b"0 0 3", b"0 0 0"), "cell volume"),
            (FRAME + FRAME.replace(b"O ", b"H "), "atom order"),
            (FRAME + b"1\n", "expected 2 atoms"),
            (FRAME, "expected 2 frames"),
            (FRAME * 3, "additional data"),
            (b"", "expected 2 frames"),
        ):
            with self.subTest(reason=reason):
                self.path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, reason):
                    verify_reference(self.path, "test", {"n_frames": 2})

    def test_isolated_single_atom_has_no_lattice(self):
        path = CONFIG / "data/Hydrogen_E0/isolated_atom_H.extxyz"
        settings = {"n_frames": 1, "natoms": 1}
        self.assertEqual(verify_reference(path, "H", settings)["natoms"], 1)
        with self.assertRaisesRegex(ValueError, "expected isolated C"):
            verify_reference(path, "C", settings)

    def test_paper_atom_count(self):
        self.path.write_bytes(FRAME)
        with self.assertRaisesRegex(ValueError, "expected 108 atoms"):
            verify_reference(self.path, "bulkAg_600K_Kapil", {"n_frames": 24881})

    def test_curated_prefix_or_full_source(self):
        source, prefix = FRAME * 5, FRAME * 3
        settings = dict(n_frames=3, source_n_frames=5, reference_sha256=digest(prefix),
                        vdos_reference_sha256=digest(source))
        self.path.write_bytes(source)
        with self.assertRaisesRegex(ValueError, "additional data"):
            verify_reference(self.path, "CuZrAl", settings)
        report = prepare_reference(self.path, self.output, "CuZrAl", settings)
        self.assertEqual(self.output.read_bytes(), prefix)
        self.assertEqual(self.path.read_bytes(), source)
        self.assertEqual(verify_reference(self.output, "CuZrAl", settings), report)
        with self.assertRaises(FileExistsError):
            prepare_reference(self.path, self.output, "CuZrAl", settings)
        already_curated = self.output.with_name("curated.extxyz")
        self.assertEqual(prepare_reference(self.output, already_curated, "CuZrAl", settings), report)
        self.assertEqual(already_curated.read_bytes(), prefix)

    def test_neither_curated_nor_full_data_can_be_substituted(self):
        self.path.write_bytes(FRAME * 5)
        settings = dict(n_frames=3, source_n_frames=5, reference_sha256=digest(FRAME * 3),
                        vdos_reference_sha256=digest(FRAME * 5))
        for key, label in (("reference_sha256", "reference"), ("vdos_reference_sha256", "source")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"{label} SHA-256"):
                prepare_reference(self.path, self.output, "CuZrAl", {**settings, key: digest(FRAME)})
            self.assertFalse(self.output.exists())
        self.path.write_bytes(FRAME * 4)
        with self.assertRaisesRegex(ValueError, "found 4"):
            prepare_reference(self.path, self.output, "CuZrAl", settings)
        self.assertFalse(self.output.exists())
