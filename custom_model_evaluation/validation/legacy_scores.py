"""Run the two original V2 analysis CLIs on one completed MD trajectory.

RDF resolves data relative to its own script. Stage byte-identical copies and
the matching timing record in scratch to avoid modifying the paper tree.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

V2 = Path(__file__).resolve().parents[2] / "paper_v2_configs"
SCRIPTS = ("rdfs/get-rdf-and-results-by-system-type-same-simulation-length.py",
           "vdos/get_normalized_VDOS.py")
SUPPORT = ("md_success.py", "metric_sources.py", "model_display_names.py", "system_filters.py",
           "paper_models.py", "trajectory_io.py", "failed_md_runs.csv", "data/ref-trajs/md_metadata.json")


def _one(path):
    with path.open(newline="") as stream:
        row, = csv.DictReader(stream)
    return row


def score_legacy(trajectory: Path, reference: Path, output: Path) -> dict[str, float]:
    """Read unrounded per-system errors, refusing failed runs and partial matches."""
    system = trajectory.parent.name
    if not trajectory.match("nvt_*.h5"):
        raise ValueError("Expected an nvt_*.h5 trajectory in its system directory")
    timing = trajectory.with_name("md_timing_" + trajectory.stem.removeprefix("nvt_") + ".csv")
    record = _one(timing)
    source = {"ase": "mlip-trajs-ase", "torchsim": "mlip-trajs-torchsim-eager"}[
        record["engine"].split("+", 1)[0]]
    meta = json.loads((V2 / "data/ref-trajs/md_metadata.json").read_text())[system]
    expected = int(meta["n_frames"])
    steps = round(1000 * meta["trajectory_length_ps"] / meta["timestep"])
    stride = int(meta.get("position_print_stride", 1))
    if (record["system"] != system or int(record["n_steps"]) != steps
            or int(record["record_interval"]) != stride
            or float(record["time_step_fs"]) != float(meta["timestep"])):
        raise ValueError("Expected a completed benchmark run with matching system, steps and cadence")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected a new or empty output directory, got {output}")

    with TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        for path in (*SUPPORT, *SCRIPTS):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(V2 / path, root / path)
        ref_dir = root / "data/ref-trajs" / system
        ref_dir.mkdir()
        shutil.copyfile(reference, ref_dir / "traj.extxyz")
        md_dir = root / "data" / source / system
        md_dir.mkdir(parents=True)
        for path in (trajectory, timing):
            shutil.copyfile(path, md_dir / path.name)
        for script in SCRIPTS:
            family = Path(script).parent.name
            cmd = [sys.executable, script, "--source", source, "--system", system,
                   "--results-dir", str(output / family)]
            log = output / f"{family}.log"
            with log.open("w") as handle:
                result = subprocess.run(cmd, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode or "[PENALTY]" in log.read_text():
                raise RuntimeError(f"Original {family} calculation failed or assigned a penalty. See {log}")

    vdos = _one(output / "vdos" / source / "vdos_pair_errors_ev_normalized_same_simulation_length.csv")
    rdf = _one(output / "rdfs" / source / f"rdf_similarity_scores_same_simulation_length_{vdos['model']}.csv")
    if (vdos["failure_reason"] or vdos["system"] != system or rdf["System"] != system
            or int(vdos["matched_frames"]) != expected or int(vdos["reference_frames"]) != expected
            or int(vdos["mlip_frames"]) != steps // stride + 1):
        raise ValueError("V2 scores are incomplete or the selected trajectory lengths differ")
    scores = {"rdf_error_pct": float(rdf["RDF_Error"]),
              "vdos_error_pct": float(vdos["vdos_error_percent"])}
    if not all(0 <= v <= 100 for v in scores.values()):
        raise ValueError("Invalid percentage in V2 output")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_legacy(args.trajectory, args.reference, args.output_dir), indent=2))
