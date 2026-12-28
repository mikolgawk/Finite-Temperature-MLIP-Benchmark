# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["ase==3.27.0", "h5py>=3.11", "numpy>=1.26"]
# ///
"""Test the custom ASE runner on a generated 32-atom silver cell."""

import argparse
import csv
from pathlib import Path
import sys
from tempfile import mkdtemp

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from custom_model_evaluation.md_eager import _ase_runner
from custom_model_evaluation.demo import prepare_input, SYSTEM, STEPS


def check_output(directory, natoms):
    trajectory = directory / "nvt_demo-ase.h5"
    with h5py.File(trajectory) as handle:
        for name in ("positions", "velocities"):
            values = handle["data"][name][:]
            if values.shape != (STEPS + 1, natoms, 3) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in {trajectory}")
    timing = directory / "md_timing_demo-ase.csv"
    with timing.open(newline="") as stream:
        row, = csv.DictReader(stream)
    if (row["system"] != SYSTEM or int(row["n_steps"]) != STEPS
            or not 0 < float(row["seconds_per_step"]) < float("inf")):
        raise ValueError(f"Invalid step count or timing in {timing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-loader", default=str(HERE / "ase_emt.py"),
                        help="ASE loader path or module, optionally followed by :FUNCTION")
    parser.add_argument("--output-dir", type=Path,
                        help="New directory for this test (default: a fresh folder under output/quickstart)")
    args = parser.parse_args()

    if args.output_dir is None:
        base = ROOT / "output" / "quickstart"
        base.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="run-", dir=base))
    else:
        directory = args.output_dir.expanduser().resolve()
        if directory.exists():
            parser.error(f"{directory} already exists. Choose a new output directory.")
        directory.mkdir(parents=True)

    print(f"ASE integration test on generated silver. Files: {directory}")
    metadata, natoms = prepare_input(directory)
    status = _ase_runner.main([
        "--model-name", "demo", "--model-loader", args.model_loader,
        "--metadata", str(metadata), "--output-root", str(directory), "--fail-fast",
    ])
    if status:
        return status
    check_output(directory / SYSTEM, natoms)
    print(f"Verified {STEPS} MD steps, {STEPS + 1} frames and one timing record.")
    print("This short test checks the interface only. No benchmark score was calculated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
