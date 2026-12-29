"""Multi-run comparisons need only the manifest and saved scores of each run."""

from contextlib import redirect_stderr
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import test_comparison as fixtures
from .cli import main, parse_args
from .comparison import COMBINED, COST, PRESSURE, RDF, VDOS, build_run_tables
from .test_report import Attachments
from .workflow import FIELDS


AG, AU, H = fixtures.AG, fixtures.AU, fixtures.H
PET = "pet-omat-xl-torchscript"


class CompareRunsTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = fixtures.ComparisonTables()
        self.archive.setUpClass()

    def save(self, folder, systems=None, model=PET, *, change=None, device="cpu"):
        # All fixtures use the same custom model name, as with different checkpoints.
        run = self.root / folder
        run.mkdir()
        self.archive.select(systems, model)
        config, results = self.archive.manifest, self.archive.results
        config["runtime_device"] = device
        if change:
            change(config, results)
        (run / "run.json").write_text(json.dumps(config))
        with (run / "per_system_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(results.values())
        return run

    def test_common_systems_recompute_every_model_and_keep_penalties(self):
        a = self.save("run A", [AG, H, AU], "chgnet")
        b = self.save("run B", [H, AG, fixtures.PT_WATER])
        configs, rows, details, key = build_run_tables([a, b])
        self.assertEqual((len(configs), len(rows), len(details), key), (2, 19, 6, RDF))
        self.assertEqual([r["custom"] for r in rows], [True] * 2 + [False] * 17)
        self.assertNotEqual(rows[0]["label"], rows[1]["label"])
        ids = {r["run_id"] for r in rows[:2]}
        self.assertEqual(len(ids), 2)
        self.assertEqual({d["run_id"] for d in details}, ids)
        for d in details:
            self.assertEqual(d["matched"], d["system"] in (AG, H))
            self.assertEqual(bool(d["exclusion"]), not d["matched"])
        self.assertEqual(rows[0]["timed_systems"], 1)
        self.assertIsNone(rows[0]["paper_frontier"])
        self.assertEqual([row["failed_systems"] for row in rows[:2]], [1, 0])
        failure, = [d for d in details if d["status"] == "unstable"]
        self.assertEqual((failure[RDF], failure[VDOS], failure[COST]), (100, 100, None))
        for i, row in enumerate(rows):
            source = self.archive.pairs[("chgnet", PET)[i] if i < 2 else row["model"]]
            self.assertEqual(row["matched_systems"], 2)
            self.assertIsNone(row[PRESSURE])
            self.assertIsNone(row[COMBINED])
            for metric in (RDF, VDOS, COST):
                values = [float(source[s][metric]) for s in (AG, H) if source[s][metric]]
                self.assertAlmostEqual(row[metric], fmean(values))
        for metric in (RDF, VDOS):
            for row in rows:
                rank = 1 + sum(r[metric] < row[metric] - 1e-12 for r in rows)
                self.assertEqual(row[metric + "_rank"], rank)

    def test_ties_and_metric_specific_coverage(self):
        def missing(config, rows):
            rows[AU].update(status="error", rdf_error_pct=None)

        a = self.save("first", [AG, AU])
        b = self.save("second", [AG, AU])
        c = self.save("partial", [AG, AU], change=missing)
        _, rows, _, _ = build_run_tables([a, b, c])
        replay = next(r for r in rows[3:] if r["model"] == PET)
        self.assertIsNone(rows[2][RDF])
        self.assertIsNone(rows[2][RDF + "_rank"])
        for metric, n in ((RDF, 2), (VDOS, 3)):
            rank = metric + "_rank"
            self.assertIsNotNone(replay[rank])
            for row in rows[:n]:
                self.assertEqual(row[rank], replay[rank])
                self.assertEqual(row[rank + "_count"], 17 + n)

    def test_pressure_and_combined_require_the_full_eligible_sets(self):
        a, b = self.save("a"), self.save("b", model="chgnet")
        _, rows, _, key = build_run_tables([a, b])
        self.assertEqual(key, COMBINED)
        for row, name in zip(rows[:2], (PET, "chgnet")):
            self.archive.check_means(row, self.archive.means[name])
            self.assertIsNotNone(row[COMBINED + "_rank"])

        for row in rows:
            name = {"R1": PET, "R2": "chgnet"}.get(row["run_id"], row["model"])
            archived = self.archive.means[name]
            self.assertEqual(row["pressure_timed_systems"], int(archived["pressure_n"]))
            self.assertAlmostEqual(row["pressure_us_per_step_per_atom"], float(archived["pressure_us_atom"]))
            self.assertEqual(row["paper_frontier"], row["combined_paper_frontier"])

        eligible = [s for s in self.archive.results if s not in fixtures.EXCLUDED]
        c = self.save("c", eligible)
        _, rows, _, _ = build_run_tables([a, c])
        self.assertEqual(rows[0]["matched_systems"], 12)
        self.assertTrue(all(r[PRESSURE + "_rank"] is not None and r[COMBINED] is None for r in rows))

    def test_different_settings_or_disjoint_runs_do_not_rank(self):
        def changed(config, rows):
            config["systems"][AG]["metadata"]["temperature"] += 5
            rows[AU]["n_steps"] -= 1

        a = self.save("a", [AG, AU])
        for b in (self.save("disjoint", [H]), self.save("changed", [AG, AU], change=changed)):
            with self.subTest(run=b.name):
                _, rows, details, key = build_run_tables([a, b])
                self.assertIsNone(key)
                self.assertTrue(all(r["matched_systems"] == 0 and r[RDF + "_rank"] is None for r in rows))
                self.assertTrue(details and all(not d["matched"] for d in details))

    def test_conflicting_reference_digests_exclude_only_the_affected_system(self):
        def change(digest):
            def annotate(config, rows):
                config["systems"][AG]["metadata"].update(public_reference=True, public_sha256=digest)
            return annotate

        a = self.save("a", [AG, AU], change=change("a" * 64))
        b = self.save("b", [AG, AU], change=change("b" * 64))
        _, rows, details, _ = build_run_tables([a, b])
        self.assertTrue(all(r["matched_systems"] == 1 for r in rows))
        for d in details:
            self.assertEqual(d["matched"], d["system"] == AU)
            if not d["matched"]:
                self.assertIn("reference", d["exclusion"].lower())
                self.assertIsNone(d[RDF + "_rank"])

    def test_reject_ambiguous_or_invalid_saved_inputs(self):
        good = self.save("good", [AG, AU])
        cases = {
            "quick": lambda config, rows: config.update(quick=True),
            "partial": lambda config, rows: rows.pop(AU),
            "foreign": lambda config, rows: rows[AG].update(model="another-model"),
            "nan": lambda config, rows: rows[AG].update(vdos_error_pct="NaN"),
            "timed_failure": lambda config, rows: rows[AG].update(
                status="failed_md", rdf_error_pct=100, vdos_error_pct=100,
                pressure_status="penalty", pressure_error_pct=100),
            "invalid_penalty": lambda config, rows: rows[AG].update(status="unstable", us_per_step_per_atom=None),
        }
        for name, change in cases.items():
            bad = self.save(name, [AG, AU], change=change)
            with self.subTest(case=name), self.assertRaises(ValueError):
                build_run_tables([good, bad])
        with self.assertRaises(ValueError):
            build_run_tables([good, good / ".." / good.name])

    def test_comparison_only_accepts_saved_inputs_and_a_separate_destination(self):
        args = ["--compare-runs", "a", "b"]
        self.assertEqual(parse_args(args).output_dir, Path("results/comparison").absolute())
        for flags in (args[:-1], args + ["--compare"], args + ["--resume"],
                      args + ["--model", "chgnet"], args + ["--download-data"]):
            with self.subTest(args=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(flags)
        a, b = self.save("a", [AG]), self.save("b", [AU])
        for out in (a, a / "nested"):
            with self.subTest(output=out), redirect_stderr(StringIO()):
                self.assertEqual(main(["--compare-runs", str(a), str(b), "--output-dir", str(out)]), 2)
                self.assertFalse((out / "report.html").exists())

    def test_portable_report_from_read_only_inputs(self):
        a = self.save("model one", [AG, AU])
        b = self.save("model two", [AG], device="cuda:0")
        out = self.root / "report"

        def snapshot():
            return {p: p.read_bytes() for root in (a, b) for p in root.rglob("*") if p.is_file()}

        before = snapshot()
        with patch("custom_model_evaluation.cli.Adapter", side_effect=AssertionError("Loaded model")):
            self.assertEqual(main(["--compare-runs", str(a), str(b), "--output-dir", str(out)]), 0)
        self.assertEqual(snapshot(), before)
        html = (out / "report.html").read_text()
        page = Attachments()
        page.feed(html)
        self.assertIn("cpu", html.lower())
        self.assertIn("cuda:0", html.lower())
        for file, count in (("model_comparison.csv", 19), ("per_system_comparison.csv", 3)):
            self.assertEqual(page.tables[file], (out / file).read_bytes())
            with (out / file).open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), count)
        for stem in ("errors", "pareto", "pareto_vdos"):
            self.assertIn((out / f"{stem}.png").read_bytes(), page.figures)
            self.assertTrue((out / f"{stem}.svg").is_file())

        # Refresh the same report on a disjoint selection. No previous ranks or
        # plots may survive in the new results, even inside the embedded CSV.
        c = self.save("model three", [H])
        self.assertEqual(main(["--compare-runs", str(a), str(c), "--output-dir", str(out)]), 0)
        refreshed = Attachments()
        refreshed.feed((out / "report.html").read_text())
        self.assertFalse(refreshed.figures)
        self.assertFalse(list(out.glob("*.png")) or list(out.glob("*.svg")))
        summary = refreshed.tables["model_comparison.csv"].decode().splitlines()
        self.assertTrue(all(not row[RDF + "_rank"] for row in csv.DictReader(summary)))
        self.assertEqual(snapshot(), before)

    def test_output_safety_and_escaped_local_notes(self):
        def note(config, rows):
            rows[AG].update(notes="<script>unsafe()</script>", status="error", rdf_error_pct=None)

        a = self.save("first", [AG], change=note)
        b = self.save("second", [H])
        out = self.root / "report"
        out.mkdir()
        command = ["--compare-runs", str(a), str(b), "--output-dir", str(out)]
        previous = out / "report.html"
        previous.write_text("unrelated content")
        with redirect_stderr(StringIO()):
            self.assertEqual(main(command), 2)
        self.assertEqual(previous.read_text(), "unrelated content")
        previous.unlink()
        self.assertEqual(main(command), 0)
        report = previous.read_text()
        self.assertIn("&lt;script&gt;", report)
        self.assertNotIn("<script>", report)
        self.assertIn("No common paper systems", report)
        with patch("custom_model_evaluation.comparison._export", side_effect=OSError("write error")):
            with redirect_stderr(StringIO()):
                self.assertEqual(main(command), 2)
        self.assertEqual(previous.read_text(), report)

    def test_wrong_saved_frame_count_and_missing_timed_cell_do_not_rank(self):
        def mismatched(config, rows):
            rows[AG]["n_frames"] = 11
            rows[AU]["natoms"] = None

        a = self.save("a", [AG, AU, H])
        b = self.save("b", [AG, AU, H], change=mismatched)
        _, rows, details, _ = build_run_tables([a, b])
        self.assertEqual({r["matched_systems"] for r in rows}, {1})
        self.assertEqual({d["system"] for d in details if d["matched"]}, {H})

    def test_frontier_prefers_metric_with_more_timed_users(self):
        def partial(config, rows):
            rows[AG].update(status="error", rdf_error_pct=None)

        a = self.save("a", [AG])
        b = self.save("b", [AG], change=partial)
        _, rows, details, key = build_run_tables([a, b])
        self.assertEqual(key, VDOS)
        self.assertEqual(rows[0]["frontier_metric"], VDOS)
        self.assertEqual(details[0][RDF + "_rank_count"], 18)
        self.assertEqual(details[1][VDOS + "_rank_count"], 19)
