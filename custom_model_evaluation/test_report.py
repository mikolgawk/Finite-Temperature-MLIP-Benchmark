"""Verify offline comparisons, exported attachments and regeneration without an MLIP."""

import base64
import csv
from html.parser import HTMLParser
from unittest import TestCase
from unittest.mock import patch

from . import test_comparison as fixtures
from .cli import main


class Attachments(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = {}
        self.figures = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "download" in attrs:
            self.tables[attrs["download"]] = base64.b64decode(attrs["href"].split(",", 1)[1])
        elif tag == "img":
            self.figures.append(base64.b64decode(attrs["src"].split(",", 1)[1]))


class ReportTests(TestCase):
    def test_portable_report_and_rebuild(self):
        data = fixtures.ComparisonTables()
        data.setUpClass()
        data.setUp()
        self.addCleanup(data.doCleanups)
        data.compare()
        root = data.root / "comparison"

        def generate():
            with patch("custom_model_evaluation.cli.Adapter", side_effect=AssertionError("Loaded model")):
                self.assertEqual(main(["--output-dir", str(data.root), "--compare"]), 0)
            content = (root / "report.html").read_text()
            page = Attachments()
            page.feed(content)
            self.assertEqual(set(page.tables), {"model_comparison.csv", "per_system_comparison.csv"})
            for filename, payload in page.tables.items():
                self.assertEqual(payload, (root / filename).read_bytes())
            for path, image in zip(("errors", "pareto"), page.figures):
                self.assertEqual(image, (root / f"{path}.png").read_bytes())
                self.assertTrue((root / f"{path}.svg").exists())
            return content, page

        content, page = generate()
        self.assertEqual(len(page.figures), 2)
        self.assertIn("Combined error", content)
        self.assertIn("RTX A6000", content)
        with (root / "model_comparison.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 18)
        # An incompatible run must never inherit valid-looking historical charts.
        data.select([fixtures.AG])
        data.manifest["systems"][fixtures.AG]["metadata"]["timestep"] = 99
        data.results[fixtures.AG].update(status="error", notes="<script>example</script>")
        data.compare()
        content, page = generate()
        self.assertNotIn("<script>", content)
        self.assertIn("&lt;script&gt;", content)
        self.assertIn("0 of 14", content)
        self.assertFalse(page.figures or list(root.glob("*.png")) or list(root.glob("*.svg")))
