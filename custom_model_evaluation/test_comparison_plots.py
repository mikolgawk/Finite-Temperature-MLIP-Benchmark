"""Comparison plotting tests use no trajectories or network."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from xml.etree import ElementTree

from .comparison_plots import pareto_indices, render_plots, run_colour


def model(label, timing, error, custom=False):
    return {"label": label, "tier": None if custom else 2, "custom": custom,
            "rdf_error_pct": error, "vdos_error_pct": 10,
            "pressure_error_pct": None, "combined_error_pct": None,
            "us_per_step_per_atom": timing}


class ComparisonPlots(TestCase):
    def test_dominance_preserves_ties_and_excludes_unmatched_hardware(self):
        rows = [model("A", 2, 4), model("B", 2, 4), model("C", 2, 5),
                model("D", 3, 4), model("E", 1, 8), model("F", None, 1),
                model("G", 1, None), model("H", 0, 0), model("New", 1, 3, True)]
        self.assertEqual(pareto_indices(rows), set())
        self.assertEqual(pareto_indices(rows, y_key="rdf_error_pct"), {0, 1, 4})
        self.assertEqual(pareto_indices(rows, y_key="rdf_error_pct", timing_comparable=True), {8})

    def test_no_matching_scores(self):
        with TemporaryDirectory() as folder:
            rows = [model("A", 2, 4), model("New", 2, 4, True)]
            rows[0].update(rdf_error_pct=None, vdos_error_pct=None)
            self.assertEqual(render_plots(rows, Path(folder)), [])
            self.assertFalse(list(Path(folder).iterdir()))

    @skipUnless(find_spec("matplotlib"), "Requires Matplotlib")
    def test_subset_uses_selected_observable_and_omits_pressure(self):
        rows = [model("A", 10, 4), model("B", 123, 3), model("X" * 140, 8, 2, True)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(render_plots(rows, root), [root / "errors.png"])
            self.assertFalse((root / "pareto.svg").exists())
            charts = render_plots(rows, root, y_key="rdf_error_pct", y_label="RDF error (%)")
            self.assertEqual(charts, [root / "errors.png", root / "pareto.png"])
            for path in charts:
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
                strings = " ".join(ElementTree.parse(path.with_suffix(".svg")).getroot().itertext())
                self.assertNotIn("Pressure", strings)
                self.assertNotIn("Combined", strings)
                self.assertIn("RDF", strings)
                self.assertNotIn("X" * 140, strings)
                if path.stem == "pareto":
                    self.assertIn("RDF error (%)", strings)
                    self.assertIn("hardware", strings)

    @skipUnless(find_spec("matplotlib"), "Requires Matplotlib")
    def test_multi_run_colours_follow_input_order_and_ties_share_a_number(self):
        rows = [model("A · missing", None, None, True), model("B · first", 1, 3, True),
                model("Paper", 2, 2), model("C · tied", 1, 3, True),
                model("D · untimed", None, 1, True)]
        rows[0]["vdos_error_pct"] = None
        original = [dict(r) for r in rows]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            charts = render_plots(rows, root, y_key="rdf_error_pct", y_label="RDF error (%)")
            self.assertEqual(charts, [root / "errors.png", root / "pareto.png"])
            for name in ("errors", "pareto"):
                svg = ElementTree.parse(root / f"{name}.svg")
                texts = [node for node in svg.iter() if node.tag.endswith("}text")]
                styles = {node.text: node.get("style", "").lower() for node in texts}
                for i, label in enumerate(("B · first", "C · tied"), 1):
                    self.assertIn(run_colour(i).lower(), styles[label])
                if name == "errors":
                    self.assertIn("A · missing", styles)
                    self.assertIn("D · untimed", styles)
                else:
                    self.assertNotIn("A · missing", styles)
                    self.assertNotIn("D · untimed", styles)
                    self.assertIn("Your runs", styles)
                    self.assertIn("Shared numbers", " ".join(t for t in styles if t))
                    # The two custom points tie, so the table uses the same number twice.
                    numbers = [texts[i - 1].text for i, node in enumerate(texts)
                               if node.text in {"B · first", "C · tied", "Paper"}]
                    self.assertEqual(numbers, ["1", "1", "2"])
        self.assertEqual(rows, original)

    def test_archived_frontiers(self):
        import csv
        from collections import defaultdict

        root = Path(__file__).resolve().parents[1] / "paper_v2_configs/manuscript_figures"
        cohorts = defaultdict(list)
        with (root / "pareto_per_atom/pareto_values.csv").open() as f:
            for row in csv.DictReader(f):
                cohorts[row["figure_file"], row["cohort"]].append(row)
        self.assertEqual(sum(map(len, cohorts.values())), 109)
        for key, group in cohorts.items():
            with self.subTest(figure_and_backend=key):
                points = [dict(custom=False, us_per_step_per_atom=float(r["mean_us_per_step_per_atom"]),
                               error=float(r["error_pct"])) for r in group]
                expected = {i for i, r in enumerate(group) if r["pareto_per_atom"] == "True"}
                self.assertEqual(pareto_indices(points, y_key="error"), expected)
