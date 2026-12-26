"""Regression tests for the standard per-atom Pareto plots."""

import csv
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

from metric_sources import TORCHSIM_ACCELERATED, model_trajectory_source
from pareto_timing import COST_COLUMN, atom_count, mean_timings
from test_system_filters import load_module


ARCHIVE = Path(__file__).resolve().parent / "manuscript_figures/pareto_per_atom"


class ParetoTimingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_count_all_atoms_from_trajectory_or_reference_header(self):
        directory = self.root / "timings" / "slab"
        directory.mkdir(parents=True)
        path = directory / "md_timing_model.csv"
        path.write_text("seconds_per_step\n0.04\n")
        with self.assertRaisesRegex(ValueError, "Missing atom count"):
            mean_timings(directory.parent, str)
        ref = self.root / "ref-trajs" / "slab" / "traj.extxyz"
        ref.parent.mkdir(parents=True)
        ref.write_text("12\n")
        self.assertEqual(atom_count(path), 12)
        with h5py.File(directory / "nvt_model.h5", "w") as trajectory:
            trajectory["data/atomic_numbers"] = np.ones((1, 108))
        self.assertEqual(atom_count(path), 108)
        for invalid in (0, -1, 2.5, "nan"):
            with self.assertRaisesRegex(ValueError, "Invalid natoms"):
                atom_count(path, {"natoms": invalid})

    def test_standard_workflows_reproduce_manuscript_costs_and_frontiers(self):
        # Rebuild the MD-runner directory layout using only the archived timings.
        with (ARCHIVE / "source/timings_and_errors.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                model, system = row["model"], row["system"]
                source = model_trajectory_source(TORCHSIM_ACCELERATED, model)
                folder = self.root / source / system
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"nvt_{model}.h5").touch()
                (folder / f"md_timing_{model}.csv").write_text(
                    "calculator,system,n_steps,natoms,seconds_per_step\n"
                    f"{model},{system},100,{row['natoms']},{row['seconds_per_step']}\n"
                    if row["seconds_per_step"] else ""
                )
        metrics = pd.read_csv(ARCHIVE / "source/model_metrics.csv")
        rdf, pressure, vdos = (self.root / name for name in ("rdf.csv", "pressure.csv", "vdos.csv"))
        metrics[["model", "rdf"]].rename(columns={
            "model": "Calculator", "rdf": "Mean RDF Error [%]",
        }).to_csv(rdf, index=False)
        metrics[["model", "pressure"]].rename(columns={"pressure": "pressure_error_percent"}).to_csv(
            pressure, index=False,
        )
        metrics[["model", "vdos"]].rename(columns={"vdos": "vdos_error_percent"}).to_csv(vdos, index=False)
        labels = metrics.set_index("model")["label"]
        points = pd.read_csv(ARCHIVE / "pareto_values.csv")
        timings = self.root / TORCHSIM_ACCELERATED
        for script, error, score_file in (
            ("pareto_plots/figure_7.py", "Combined Error [%]", None),
            ("pareto_plots/figure_SI_13.py", "Combined Error [%]", None),
            ("rdfs/figure_SI_14.py", "RDF Error [%]", rdf),
            ("pressures/figure_SI_15.py", "pressure_error", pressure),
            ("vdos/figure_SI_16.py", "VDOS Error [%]", vdos),
        ):
            with self.subTest(script=script):
                module = load_module(script)
                if score_file is None:
                    frame = module.load_and_merge(
                        timings, pressure, 10, True, rdf_metrics_file=rdf, vdos_metrics_file=vdos,
                    )
                elif score_file == pressure:
                    frame, _ = module.load_and_merge(timings, pressure)
                else:
                    frame = module.load_and_merge(timings, score_file)
                figure = Path(script).with_suffix(".pdf").name
                target = points.loc[points.figure_file == figure].set_index("model")
                self.assertEqual(len(frame), 17)
                self.assertEqual(set(frame.model.map(labels)), set(target.index))
                target = target.loc[frame.model.map(labels)]
                np.testing.assert_allclose(frame[COST_COLUMN], target.mean_us_per_step_per_atom)
                np.testing.assert_array_equal(frame.n_timing_systems, target.timed_systems)
                np.testing.assert_allclose(frame[error], target.error_pct)
                np.testing.assert_array_equal(module.is_pareto_optimal(frame), target.pareto_per_atom)
                # Force the two cost definitions to disagree so a regression
                # to the full-cell column cannot pass by coincidence.
                frame["mean_time_per_step_ms"] = frame["mean_time_ms_per_step"] = 1.0
                np.testing.assert_array_equal(module.is_pareto_optimal(frame), target.pareto_per_atom)


if __name__ == "__main__":
    unittest.main()
