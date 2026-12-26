"""Regression checks against the submitted Dyna-Mat benchmark tables."""

from collections import defaultdict
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from statistics import correlation, mean
import tempfile
import unittest

from source.runner_comparison import build_runner_metrics as runner
from build_pareto_inputs import CONFIG, SOURCE, build, read_csv
from matbench_scores import matbench_model_key
from metric_sources import model_trajectory_source

SRC = Path(__file__).resolve().parent / "source"
PAIRS = list(read_csv(SRC / "timings_and_errors.csv"))
METRICS = list(read_csv(SRC / "model_metrics.csv"))


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_snapshot(root):
    """Exercise the file readers with a small reconstruction of the archive layout."""
    rdf, vdos, rmse = defaultdict(list), [], []
    for row in PAIRS:
        model, system = row["model"], row["system"]
        raw = model + "-force-only"
        rdf[raw].append(dict(System=system, RDF_Error=row["rdf_error_pct"]))
        vdos.append(dict(model=raw, system=system, vdos_error_percent=row["vdos_error_pct"]))
        if row["seconds_per_step"]:
            rmse.append(dict(trajectory=f"data/ref-trajs/{system}/traj.extxyz",
                             calculator=raw, natoms=row["natoms"]))
            source = model_trajectory_source(SOURCE, model)
            table(root / "data" / source / system / f"md_timing_{raw}.csv", [
                dict(calculator=raw, system=system, seconds_per_step=row["seconds_per_step"], n_steps=100)
            ])
    for raw, rows in rdf.items():
        table(root / "rdfs/results" / SOURCE / f"rdf_similarity_scores_same_simulation_length_{raw}.csv", rows)
    table(root / "e_f_rmses/results" / SOURCE / "rmse_per_system.csv", rmse)
    table(root / "vdos/results" / SOURCE / "vdos_pair_errors_ev_normalized_same_simulation_length.csv", vdos)
    table(root / "pressures/results" / SOURCE / "model_pressure_error_metric.csv",
          [dict(model=r["model"], final_mean_pressure_error_percent=r["pressure"]) for r in METRICS])


class ManuscriptTests(unittest.TestCase):
    def test_export_matches_all_values_and_rejects_a_missing_timing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_snapshot(root)
            rebuilt = build(root)
            for filename, reference in [("timings_and_errors.csv", PAIRS), ("model_metrics.csv", METRICS)]:
                def key(r):
                    return r["model"], r.get("system")
                by_key = {key(r): r for r in rebuilt[filename]}
                self.assertEqual(len(by_key), len(reference))
                for expected in reference:
                    actual = by_key[key(expected)]
                    self.assertEqual(actual.keys(), expected.keys())
                    for field, value in expected.items():
                        if isinstance(actual[field], str):
                            self.assertEqual(actual[field], value)
                        else:
                            self.assertAlmostEqual(actual[field], float(value), places=8,
                                                   msg=f"{key(expected)} {field}")
            next((root / "data").rglob("md_timing_*.csv")).unlink()
            with self.assertRaisesRegex(ValueError, "Missing timing"):
                build(root)

    def test_s18_exports_from_current_and_legacy_timing_lists(self):
        atoms = {r["system"]: int(r["natoms"]) for r in PAIRS}
        grouped = defaultdict(dict)
        directory = SRC / "runner_comparison"
        for obs in read_csv(directory / "figure_SI_18_timings.csv"):
            grouped[obs["dataset"], obs["model"]][obs["system"]] = (
                float(obs["time_per_step_ms"]) / 1000, obs["timing_source"])
        for legacy in (False, True):
            entries = []
            expected = list(read_csv(directory / "figure_SI_18_metrics.csv"))
            for saved in expected:
                record = saved.copy()
                timings = grouped[record["dataset"], record["model"]].copy()
                # Keep a synthetic score on each system, with a different
                # Pt/water value to detect accidental inclusion or double removal.
                rdf = dict.fromkeys(atoms, float(record["RDF Error [%]"]))
                vd = dict.fromkeys(atoms, float(record["VDOS Error [%]"]))
                rdf[runner.PT] = vd[runner.PT] = 97.
                if legacy:
                    timings[runner.PT] = (0.999, "example.csv")
                    record.pop(runner.X)
                    record[runner.T] = mean(v[0] * 1000 for v in timings.values())
                    record["RDF Error [%]"] = round(mean(rdf.values()), 3)
                    record["VDOS Error [%]"] = mean(vd.values())
                entries.append((record, timings, rdf, vd))
            with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
                runner.build(atoms, entries, Path(d))
                rows = list(read_csv(Path(d) / "figure_SI_18_metrics.csv"))
                self.assertEqual(len(rows), 24)
                self.assertEqual(len(list(read_csv(Path(d) / "figure_SI_18_timings.csv"))), 299)
                for row, saved in zip(rows, expected):
                    for column in [runner.T, runner.X, runner.Y]:
                        self.assertAlmostEqual(float(row[column]), float(saved[column]), places=8)
                    self.assertEqual(row["is_pareto"], saved["is_pareto"])

    def test_figure_6_correlations_and_failure_policy(self):
        self.assertEqual(len(PAIRS), 238)
        failures = [r for r in PAIRS if not r["seconds_per_step"]]
        self.assertEqual(len(failures), 8)
        self.assertEqual({r["system"] for r in failures}, {"H_1050K_Rupp_QE"})
        for row in failures:
            self.assertEqual(float(row["rdf_error_pct"]), 100.)
            self.assertEqual(float(row["vdos_error_pct"]), 100.)
        # Only successful systems contribute to the F1 and k-SRME correlations.
        # Eligibility is independent of the error magnitude.
        for metric, expected in [("f1", [(-.74, -.82), (-.78, -.88)]),
                                 ("ksrme", [(.47, .50), (.84, .91)])]:
            column = metric + "_score"
            scores = {matbench_model_key(r["calculator"]): float(r[column])
                      for r in read_csv(CONFIG / "data/matbench-scores" / f"{metric}-scores.csv")
                      if r[column]}
            for omit, count, targets in [(set(), 11, expected[0]), ({"eq-v2-m-omat", "orb-v2"}, 9, expected[1])]:
                included = [r["model"] for r in METRICS
                            if r["model"] not in omit and matbench_model_key(r["model"]) in scores]
                self.assertEqual(len(included), count)
                x = [scores[matbench_model_key(m)] for m in included]
                for prop, target in zip(("rdf", "vdos"), targets):
                    y = [mean(float(r[prop + "_error_pct"]) for r in PAIRS
                              if r["model"] == m and r["seconds_per_step"]) for m in included]
                    self.assertEqual(round(correlation(x, y), 2), target)
        self.assertEqual(round(correlation([float(r["rdf"]) for r in METRICS],
                                           [float(r["vdos"]) for r in METRICS]), 3), .959)


if __name__ == "__main__":
    unittest.main()
