# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.11.2", "PyMuPDF==1.26.5"]
# ///
"""Rebuild the eleven manuscript PDFs from the supplied tables and compare at 200 dpi."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf

HERE = Path(__file__).resolve().parent


def pixels(path):
    with pymupdf.open(path) as document:
        if len(document) != 1:
            raise ValueError(f"Expected one page in {path}")
        image = document[0].get_pixmap(dpi=200)
        return image.width, image.height, image.samples


def run(output):
    # Copy only inputs, so a missing rendering step cannot pass by reusing a PDF.
    panels = output / "observable_panels"
    pareto = output / "pareto_per_atom"
    for directory, child in [(panels, "source"), (panels, "originals"), (pareto, "source")]:
        shutil.copytree(HERE / directory.name / child, directory / child,
                        ignore=shutil.ignore_patterns("__pycache__"))
    layers = output / "layers"
    layers.mkdir()
    for script in ("plot_rdf", "plot_rdf_s4", "plot_panels", "assemble_panels"):
        subprocess.run([sys.executable, panels / "source" / f"{script}.py", layers], check=True)
    subprocess.run([sys.executable, pareto / "source/plot_pareto.py"], check=True)
    for directory, count in [(panels, 5), (pareto, 6)]:
        ref = HERE / directory.name
        names = sorted(p.relative_to(ref) for p in (ref / "figs_v2_torchsim").rglob("*.pdf"))
        if len(names) != count:
            raise ValueError(f"Expected {count} PDFs under {ref}")
        for path in names:
            if pixels(directory / path) != pixels(ref / path):
                raise ValueError(f"Rendered output changed: {path}")
    with (pareto / "pareto_values.csv").open(newline="") as f, (
        HERE / pareto.name / "pareto_values.csv"
    ).open(newline="") as reference:
        values = list(csv.DictReader(f))
        if len(values) != 109 or values != list(csv.DictReader(reference)):
            raise ValueError("Pareto table differs from the submission snapshot")
    print("Verified 11 PDFs at 200 dpi and all 109 Pareto rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Retain the generated files in a new directory")
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True)
        run(args.output_dir.resolve())
    else:
        with TemporaryDirectory() as path:
            run(Path(path))
