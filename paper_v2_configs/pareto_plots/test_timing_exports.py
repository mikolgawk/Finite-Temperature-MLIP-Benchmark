"""Timing exports should be portable without changing paths used to load trajectories."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import pandas as pd


class TimingExportTests(unittest.TestCase):
    def test_only_repository_paths_become_relative_on_export(self):
        here = Path(__file__).resolve().parent
        write = runpy.run_path(str(here / "plot-model-timings.py"))["write_observations"]
        source = "paper_v2_configs/data/example/timing.csv"
        structure = "paper_v2_configs/data/example/traj.h5"
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "observations.csv"
            external = str(Path(tmp) / "other.csv")
            frame = pd.DataFrame({
                "source_file": [str(here.parents[1] / source), external],
                "structure_source_file": [str(here.parents[1] / structure), "other.h5"],
                "seconds_per_step": [0.1, 0.2],
            })
            original = frame.copy()
            write(frame, csv_path)
            exported = pd.read_csv(csv_path)
            self.assertEqual(exported["source_file"].tolist(), [source, external])
            self.assertEqual(exported["structure_source_file"].tolist(), [structure, "other.h5"])
            self.assertEqual(exported["seconds_per_step"].tolist(), [0.1, 0.2])
            pd.testing.assert_frame_equal(frame, original)
            write(frame.drop(columns="structure_source_file"), csv_path)
            self.assertEqual(pd.read_csv(csv_path)["source_file"].tolist(), [source, external])
