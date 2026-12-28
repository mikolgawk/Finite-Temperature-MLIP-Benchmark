"""Mirror selection and safe streaming checks with synthetic files."""

from email.message import Message
from io import BytesIO
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import Request
from zipfile import ZipFile, ZipInfo

from .reference_source import _Redirects, open_source


TRAJ = "bulkAg/traj.extxyz"


def response(payload, content_type="application/octet-stream"):
    stream = BytesIO(payload)
    stream.headers = Message()
    stream.headers["Content-Type"] = content_type
    return stream


class ReferenceSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_local_directory_nested_and_ambiguous(self):
        path = self.root / "wrapper" / TRAJ
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")
        with open_source(self.root, self.root) as source:
            with source.open_file(TRAJ) as stream:
                self.assertEqual(stream.read(), b"fixture")
            with self.assertRaises(FileNotFoundError):
                source.open_file("Ag/traj.extxyz")
            with self.assertRaises(ValueError):
                source.open_file("../" + TRAJ)
        second = self.root / TRAJ
        second.parent.mkdir()
        second.write_bytes(b"duplicate")
        with open_source(self.root, self.root) as source:
            with self.assertRaisesRegex(ValueError, "multiple"):
                source.open_file(TRAJ)

    def test_archive_skip_unsafe_names_and_links(self):
        path = self.root / "mirror.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("ref-trajs/" + TRAJ, b"fixture")
            for prefix in ("../", "folder/../", "/", "C:/", "unsafe\\/"):
                archive.writestr(prefix + TRAJ, b"bad")
            symlink = ZipInfo("linked/" + TRAJ)
            symlink.external_attr = stat.S_IFLNK << 16
            archive.writestr(symlink, b"target")
        with open_source(path, self.root) as source, source.open_file(TRAJ) as stream:
            self.assertEqual(stream.read(3), b"fix")
        self.assertEqual(list(self.root.iterdir()), [path])
        with ZipFile(path, "a") as archive:
            archive.writestr(TRAJ, b"second candidate")
        with open_source(path, self.root) as source:
            with self.assertRaisesRegex(ValueError, "multiple"):
                source.open_file(TRAJ)

    @patch("custom_model_evaluation.reference_source.build_opener")
    def test_direct_zip_or_directory(self, factory):
        payload = BytesIO()
        with ZipFile(payload, "w") as zipped:
            zipped.writestr("outer/" + TRAJ, b"archived")
        get = factory.return_value.open
        get.side_effect = [response(payload.getvalue()), response(b"direct"), response(b"login", "text/html")]
        with open_source("https://files.example/DATA.ZIP?v=1", self.root) as source:
            with source.open_file(TRAJ) as stream:
                self.assertEqual(stream.read(), b"archived")
        self.assertFalse(list(self.root.iterdir()))
        with open_source("https://files.example/data/?v=2#frag", self.root) as source:
            with source.open_file("system A+/traj.extxyz") as stream:
                self.assertEqual(stream.read(), b"direct")
            self.assertEqual(get.call_args.args[0], "https://files.example/data/system%20A%2B/traj.extxyz?v=2")
            with self.assertRaisesRegex(OSError, "web page"), source.open_file(TRAJ):
                self.fail("An HTML response should fail")

    def test_redirects_invalid_source_and_sharepoint(self):
        for spec in ("ftp://files.example/data/", "https://user:password@files.example", "http://"):
            with self.assertRaises(ValueError), open_source(spec, self.root):
                self.fail("Invalid source must be rejected before a request")
        with self.assertRaises(OSError):
            _Redirects().redirect_request(Request("https://files.example"), None, 302, "", {}, "http://files.example")
        url = "https://example-my.sharepoint.com/:f:/g/sample"
        with patch("custom_model_evaluation.reference_source.SharedFolder") as share:
            with open_source(url, self.root) as source:
                self.assertIs(source, share.return_value.__enter__.return_value)
            share.assert_called_once_with(url)
