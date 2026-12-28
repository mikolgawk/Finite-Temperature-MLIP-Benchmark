"""Run from the project root with python3 -m unittest website.test_site."""
import json
import shlex
import unittest
from html.parser import HTMLParser

from website.build import load_data, render


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.targets = []
        self.scripts = []
        self.panels = {}
        self.tiers = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if attrs.get("href", "").startswith("#"):
            self.targets.append(attrs["href"][1:])
        if tag == "section":
            self.panels[attrs["id"]] = "hidden" not in attrs
        if tag == "input" and attrs.get("name") == "tier":
            self.tiers.append((attrs["value"], "checked" in attrs))
        if tag == "script" and "src" in attrs:
            self.scripts.append(attrs["src"])


class WebsiteTests(unittest.TestCase):
    def test_offline_document(self):
        page = render()
        doc = Elements()
        doc.feed(page)
        self.assertEqual(len(doc.ids), len(set(doc.ids)))
        self.assertFalse(set(doc.targets) - set(doc.ids))
        self.assertEqual(doc.scripts, [])
        self.assertIn('href="https://doi.org/10.5281/zenodo.25730319"', page)
        embedded = page.split('id="data">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(embedded), load_data())

    def test_leaderboard_navigation_and_filters(self):
        doc = Elements()
        doc.feed(render())
        self.assertEqual(doc.panels, {"rankings": True, "systems": False, "plot": False,
                                      "benchmark": False, "methods": False})
        self.assertTrue(doc.panels.keys() <= set(doc.targets))
        tiers = {str(model["tier"]) for model in load_data()["models"]}
        self.assertCountEqual(doc.tiers, [("", True)] + [(tier, False) for tier in tiers])

    def test_coverage_and_penalties(self):
        data = load_data()
        self.assertEqual(len(data["models"]), 17)
        self.assertEqual(len(data["systems"]), 14)
        public = [s for s in data["systems"] if s["public"]]
        self.assertEqual({s["id"] for s in data["systems"] if not s["public"]}, {"H_1050K_Rupp_QE"})
        self.assertEqual(len(public), 13)
        self.assertEqual(sum(s["frames"] for s in public), 223013)
        self.assertEqual({s["label"] for s in public if not s["pressureEligible"]},
                         {"CuAu", "Pt(111) / water"})
        self.assertEqual(sum(s["pressureEligible"] for s in public), 11)
        missing = [key for m in data["models"] for key, run in m["runs"].items()
                   if run["cost"] is None]
        self.assertEqual(missing, ["H_1050K_Rupp_QE"] * 8)

    def test_system_keys_match_cli_and_public_coverage(self):
        from custom_model_evaluation.cli import parse_args, select_inputs
        from custom_model_evaluation.download import UNAVAILABLE

        systems = load_data()["systems"]
        public = [s for s in systems if s["public"]]
        originals = [s for s in systems if not s["public"]]
        self.assertEqual({s["id"] for s in originals}, set(UNAVAILABLE))
        for selected in [systems, public, originals, *([s] for s in systems)]:
            keys = [s["id"] for s in selected]
            with self.subTest(systems=keys):
                args = parse_args(["--download-data", "--system",
                                   *shlex.split(" ".join(s["cliKey"] for s in selected))])
                self.assertEqual(list(select_inputs(args, downloading=True)), keys)

    def test_frontiers_match_cost_and_error(self):
        models = load_data()["models"]
        for metric, size in {"combined": 5, "pressure": 3, "rdf": 8, "vdos": 6}.items():
            cost = "pressureCost" if metric == "pressure" else "cost"
            expected = {m["id"] for m in models if not any(
                a[cost] <= m[cost] and a[metric] <= m[metric]
                and (a[cost] < m[cost] or a[metric] < m[metric]) for a in models)}
            self.assertEqual(len(expected), size)
            self.assertEqual(expected, {m["id"] for m in models if m["front"][metric]})


if __name__ == "__main__":
    unittest.main()
