"""Exercise public SharePoint folder access without contacting the network."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from .sharepoint import SharedFolder, _SameSite


SITE = "https://example-my.sharepoint.com/personal/example"
SHARE = "https://example-my.sharepoint.com/:f:/g/personal/example/sample"
PAGE = SITE + "/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fexample%2FDocuments%2FData%20Files"


class Response(BytesIO):
    def __init__(self, content=b"", content_type="text/plain"):
        super().__init__(content)
        self.headers = {"Content-Type": content_type}

    def geturl(self):
        return PAGE


def listing(*names):
    data = {"Folders": [{"Name": name} for name in names], "Files": []}
    return Response(json.dumps(data).encode(), "application/json")


class SharePointTests(unittest.TestCase):
    def setUp(self):
        factory = patch("custom_model_evaluation.sharepoint.build_opener")
        self.get = factory.start().return_value.open
        self.addCleanup(factory.stop)

    def test_direct_or_listed_wrapper(self):
        for directory, prefix in [("bulkAg", ""), ("ref-trajs", "ref-trajs/")]:
            with self.subTest(directory=directory):
                stream = Response(b"32\nreference")
                self.get.side_effect = [Response(), listing(directory), stream]
                share = SharedFolder(SHARE)
                with share as folder:
                    with folder.open_file("bulkAg/traj.extxyz") as response:
                        self.assertEqual(response.read(3), b"32\n")
                    self.assertTrue(stream.closed)
                url = self.get.call_args.args[0].full_url
                self.assertEqual(url, SITE + "/_api/web/GetFileByServerRelativePath(decodedUrl="
                                 f"'/personal/example/Documents/Data%20Files/{prefix}bulkAg/traj.extxyz')/$value")
                with self.assertRaises(RuntimeError), share.open_file("bulkAg/traj.extxyz"):
                    self.fail("A closed guest session cannot be reused")

    def test_empty_listing_or_denied_access(self):
        self.get.side_effect = [Response(), listing()]
        with self.assertRaisesRegex(FileNotFoundError, "no files"), SharedFolder(SHARE):
            self.fail("An empty share cannot supply trajectories")
        self.get.side_effect = [Response(), HTTPError(SHARE, 403, "", {}, BytesIO())]
        with self.assertRaisesRegex(PermissionError, "anonymous"), SharedFolder(SHARE):
            self.fail("Denied access should stop the downloader")

    def test_unsafe_paths_and_unexpected_responses(self):
        for link in ("http://example.sharepoint.com/test", "https://example.org/", "https://user@example.sharepoint.com/"):
            with self.assertRaises(ValueError):
                SharedFolder(link)
        with self.assertRaises(OSError):
            _SameSite().redirect_request(Request(SHARE), None, 302, "", {}, "https://example.org/login")
        self.get.side_effect = [Response(), listing("bulkAg"), Response(b"<html>", "text/html"),
                                HTTPError(SHARE, 404, "", {}, BytesIO())]
        with SharedFolder(SHARE) as folder:
            for path in ("/outside", "../outside", "folder/../parent", "folder\\..\\parent"):
                with self.assertRaises(ValueError), folder.open_file(path):
                    self.fail("Must stay below the shared directory")
            with self.assertRaisesRegex(OSError, "web page"), folder.open_file("bulkAg/traj.extxyz"):
                self.fail("An HTML page is not a trajectory")
            with self.assertRaises(FileNotFoundError), folder.open_file("bulkCu/traj.extxyz"):
                self.fail("A missing file must raise an error")
