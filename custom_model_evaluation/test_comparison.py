"""Offline tests of matched-system tables against the submitted V2 data."""

import csv
import json
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
import unittest

from .comparison import COMBINED, COST, PRESSURE, RDF, VDOS, build_tables
from .workflow import FIELDS

V2 = Path(__file__).resolve().parents[1] / "paper_v2_configs"
SOURCE = V2 / "manuscript_figures/pareto_per_atom/source"
AG = "bulkAg_600K_Kapil"
AU = "bulkAu_1500K_Kapil"
H = "H_1050K_Rupp_QE"
PT_WATER = "Pt111w24H2O_380K_Heenen_VASP"
CU_AU = "bulkCuAu_500K-Artrith_VASP"
EXCLUDED = {PT_WATER, CU_AU}


def _read(name):
    with (SOURCE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class ComparisonTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((V2 / "data/ref-trajs/md_metadata.json").read_text())
        cls.means = {r["model"]: r for r in _read("model_metrics.csv")}
        cls.pairs = {}
        for pair in _read("timings_and_errors.csv"):
            cls.pairs.setdefault(pair["model"], {})[pair["system"]] = pair

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.select()

    def select(self, systems=None, model="pet-omat-xl-torchscript"):
        source = self.pairs[model]
        self.manifest = dict(model="candidate", backend="ase", accelerated=False, quick=False, metrics=[
            "rdf", "vdos", "pressure", "timing"], systems={})
        self.results = {}
        # Only aggregate pressure is archived. Synthesize the successful pressure
        # scores to reproduce each aggregate after inclusion of any failed runs.
        eligible = set(source) - EXCLUDED
        failed = sum(not source[s][COST] for s in eligible)
        mean = float(self.means[model]["pressure"])
        pressure = (len(eligible) * mean - failed * 100) / (len(eligible) - failed)
        for name in source if systems is None else systems:
            pair = source[name]
            meta = dict(self.catalog[name])
            self.manifest["systems"][name] = dict(metadata=meta, reference=f"/tmp/{name}/traj.extxyz")
            complete = bool(pair[COST])
            steps = round(1000 * meta["trajectory_length_ps"] / meta["timestep"])
            row = dict(system=name, model="candidate", backend="ase", quick=False, mode="eager",
                       natoms=pair["natoms"] if complete else None,
                       n_steps=steps if complete else None, status="ok" if complete else "unstable",
                       pressure_status="excluded" if name in EXCLUDED else "ok" if complete else "penalty")
            row.update({k: pair[k] for k in (RDF, VDOS, COST)})
            if name not in EXCLUDED:
                row[PRESSURE] = pressure if complete else 100.0
            self.results[name] = row

    def compare(self, rows=None):
        (self.root / "run.json").write_text(json.dumps(self.manifest))
        with (self.root / "per_system_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.results.values() if rows is None else rows)
        _, models, details, key = build_tables(self.root)
        return models, details, key

    def check_means(self, row, expected):
        self.assertEqual(row["matched_systems"], 14)
        self.assertEqual(row["timed_systems"], int(expected["all_n"]))
        for column, archived in ((RDF, "rdf"), (VDOS, "vdos"), (PRESSURE, "pressure"),
                                 (COMBINED, "combined"), (COST, "all_us_atom")):
            self.assertAlmostEqual(row[column], float(expected[archived]), places=10, msg=column)

    def test_replay_all_models_and_full_three_way_score(self):
        self.assertEqual(len(self.means), 17)
        for model, expected in self.means.items():
            with self.subTest(model=model):
                self.select(model=model)
                rows, details, key = self.compare()
                self.assertEqual(key, COMBINED)
                self.assertEqual(len(details), 14)
                self.assertTrue(all(d["matched"] for d in details))
                self.assertEqual(len(rows), 18)
                self.assertTrue(rows[0]["custom"])
                self.assertIsNone(rows[0]["paper_frontier"])
                self.check_means(rows[0], expected)
                replayed = next(r for r in rows[1:] if r["model"] == model)
                for metric in (RDF, VDOS, PRESSURE, COMBINED):
                    rank = metric + "_rank"
                    self.assertEqual(rows[0][rank], replayed[rank], msg=metric)
        for row in rows[1:]:
            expected = self.means[row["model"]]
            self.assertEqual(row["label"], expected["label"])
            self.assertEqual(row["tier"], int(expected["tier"]))
            self.check_means(row, expected)

    def test_subset_uses_matched_means_medians_and_ranks(self):
        self.select([AG, AU])
        self.manifest["systems"][AG]["metadata"].update(public_reference=True, public_sha256="example")
        rows, details, key = self.compare()
        self.assertEqual(key, RDF)
        for row in rows:
            self.assertEqual(row["matched_systems"], 2)
            self.assertIsNone(row[PRESSURE])
            self.assertIsNone(row[COMBINED])
            self.assertIsNone(row[PRESSURE + "_rank"])
            if not row["custom"]:
                pairs = self.pairs[row["model"]]
                for metric in (RDF, VDOS, COST):
                    expected = fmean(float(pairs[s][metric]) for s in (AG, AU))
                    self.assertAlmostEqual(row[metric], expected, places=12)
        for detail in details:
            for metric in (RDF, VDOS):
                baseline = [float(p[detail["system"]][metric]) for p in self.pairs.values()]
                self.assertEqual(detail["paper_median_" + metric], median(baseline))
                self.assertEqual(detail[metric + "_rank"], 1 + sum(v < detail[metric] for v in baseline))

    def test_pressure_requires_all_twelve_and_combined_requires_fourteen(self):
        self.select([s for s in self.results if s not in EXCLUDED])
        rows, _, key = self.compare()
        self.assertEqual(key, RDF)
        self.assertTrue(all(r[PRESSURE] is not None and r[COMBINED] is None for r in rows))
        self.results[AG].update(pressure_status="unsupported", pressure_error_pct=None)
        rows, _, _ = self.compare()
        self.assertTrue(all(r[PRESSURE] is None and r[COMBINED] is None for r in rows))

    def test_failed_system_preserves_penalties_without_timing(self):
        self.select([H, AG], model="chgnet")
        rows, details, _ = self.compare()
        failed = next(d for d in details if d["system"] == H)
        self.assertEqual(failed["status"], "unstable")
        self.assertIsNone(failed[COST])
        self.assertEqual([failed[k] for k in (RDF, VDOS, PRESSURE)], [100, 100, 100])
        for row in (rows[0], next(r for r in rows if r["model"] == "chgnet")):
            self.assertEqual(row["timed_systems"], 1)
            self.assertEqual(row[COST], float(self.pairs["chgnet"][AG][COST]))
            self.assertEqual(row[RDF], (100 + float(self.pairs["chgnet"][AG][RDF])) / 2)

        self.select([H], model="chgnet")
        rows, _, _ = self.compare()
        for row in (rows[0], next(r for r in rows if r["model"] == "chgnet")):
            self.assertEqual(row["timed_systems"], 0)
            self.assertIsNone(row[COST])
            self.assertIsNone(row["paper_frontier"])
            self.assertEqual(row[RDF], 100.0)

    def test_missing_metric_is_neither_a_penalty_nor_a_partial_average(self):
        self.select([AG, AU])
        self.results[AG].update(status="error", rdf_error_pct=None)
        rows, _, key = self.compare()
        self.assertIsNone(rows[0][RDF])
        self.assertTrue(all(r[RDF + "_rank"] is None for r in rows))
        self.assertEqual(key, VDOS)
        self.results[AG][VDOS] = None
        rows, _, key = self.compare()
        self.assertIsNone(key)
        self.assertIsNone(rows[0][VDOS])

    def test_incompatible_and_unknown_systems_remain_visible_but_unranked(self):
        self.select([AG, AU, H, PT_WATER])
        self.manifest["systems"][AG]["metadata"]["temperature"] += 1
        self.results[AU]["n_steps"] -= 1
        self.results[H]["natoms"] = 1
        self.manifest["systems"]["other"] = self.manifest["systems"].pop(PT_WATER)
        self.results[PT_WATER]["system"] = "other"
        rows, details, key = self.compare()
        self.assertEqual(len(details), 4)
        self.assertTrue(all(not d["matched"] and d[RDF + "_rank"] is None for d in details))
        self.assertTrue(all(r["matched_systems"] == 0 and r[COST] is None for r in rows))
        self.assertIsNone(key)

    def test_reject_quick_empty_incomplete_duplicate_and_foreign_rows(self):
        self.select([AG, AU])
        first, second = self.results.values()
        for case in ([], [first], [first, first, second], [first, dict(second, model="other")],
                     [first, dict(second, backend="torchsim")], [first, dict(second, quick=True)],
                     [first, dict(second, mode="accelerated")]):
            with self.assertRaises(ValueError):
                self.compare(case)
        self.manifest["accelerated"] = True
        rows, _, _ = self.compare([dict(r, mode="accelerated") for r in (first, second)])
        self.assertEqual(rows[0]["matched_systems"], 2)
        self.manifest["quick"] = True
        with self.assertRaisesRegex(ValueError, "Quick"):
            self.compare()

    def test_pressure_only_timing_excludes_pt_water_but_includes_cuau(self):
        self.manifest["metrics"] = ["pressure", "timing"]
        for result in self.results.values():
            result[RDF] = result[VDOS] = None
        rows, _, key = self.compare()
        self.assertEqual(key, PRESSURE)
        self.assertIsNone(rows[0][COMBINED])
        for row in rows:
            expected = self.means["pet-omat-xl-torchscript" if row["custom"] else row["model"]]
            self.assertEqual(row["timed_systems"], int(expected["pressure_n"]))
            self.assertAlmostEqual(row[COST], float(expected["pressure_us_atom"]), places=10)
            self.assertIsNone(row[COMBINED + "_rank"])

    def test_reject_malformed_numeric_results(self):
        self.select([AG])
        for metric, value in ((RDF, -1), (VDOS, 101), (COST, 0), (PRESSURE, "nan"), (COST, "inf")):
            with self.subTest(metric=metric, value=value):
                with self.assertRaises(ValueError):
                    self.compare([dict(self.results[AG], **{metric: value})])
