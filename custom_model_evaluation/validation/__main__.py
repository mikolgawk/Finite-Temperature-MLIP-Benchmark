"""Validate the single-model benchmark against the V2 CHGNet / CuZrAl workflow."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys

from .._files import file_sha256
from ..workflow import write_json
from .checks import (KEYS, PUBLIC_SHA256, SCORE_ATOL_PP, archived_scores, compare_states,
                     fixed_predictions, score_both, verify_inputs)
from .legacy_md import NAME, SCRIPT, SYSTEM, V2, run_original
from .report import write_report


ROOT = V2.parent
PACKAGE = "custom_model_evaluation.validation"
DEFAULT_RUN = ROOT / "results/validation-chgnet-cuzral"


def generate(root, device):
    """Two independent full MD runs and separate fixed-input controls."""
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose an empty output directory, or use --analyze-only for {root}")
    if importlib.metadata.version("chgnet") != "0.4.2":
        raise ValueError("Install chgnet==0.4.2 for this comparison")
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, "benchmark.py", "--model", f"{SCRIPT.relative_to(ROOT)}:build_calculator",
        "--name", NAME, "--backend", "ase", "--device", device, "--system", SYSTEM,
        # Replay the original validation with the pinned, five-decimal CuZrAl input.
        "--download-data", "--data-source", "matbench", "--metrics", "rdf", "vdos",
        "--compare", "--output-dir", str(root / "cli")
    ], cwd=ROOT, check=True)
    record = json.loads((root / "cli/run.json").read_text())
    ref = Path(record["systems"][SYSTEM]["reference"])
    print(f"Running original V2 MD. See {root / 'paper/run.log'}", flush=True)
    run_original(ref, root / "paper", device)
    for mode in ("cli", "paper"):
        subprocess.run([sys.executable, "-m", PACKAGE + ".predictions", mode, device, str(ref),
                        str(root / f"{mode}-predictions.json")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", PACKAGE + ".force_control", str(ref), device,
                    str(root / "force_control.json")], cwd=ROOT, check=True)


def analyze(root, output, device):
    ref = verify_inputs(root, device)
    predictions = fixed_predictions(root)
    control = json.loads((root / "force_control.json").read_text())
    if (predictions["device"] != device or predictions["checkpoint"] != "0.3.0"
            or control != {"steps": 10, "exact_geometries": 11, "identical_saved_arrays": True}):
        raise ValueError("Missing or incompatible CHGNet controls")
    h5 = Path(SYSTEM) / f"nvt_{NAME}-ase.h5"
    paths = {"cli": root / "cli/trajectories" / h5,
             "paper": root / "paper/data/mlip-trajs-ase-eager" / h5}
    states = compare_states(paths, ref, output)
    results = {}
    archive = archived_scores()
    for mode, trajectory in paths.items():
        print(f"Checking {mode} trajectory with both scoring paths", flush=True)
        result = score_both(root, mode, trajectory, ref, output)
        result["trajectory_sha256"] = file_sha256(trajectory)
        result["minus_archive_pp"] = {k: result["current"][k] - archive[k] for k in KEYS}
        results[mode] = result
    versions = {k: importlib.metadata.version(k) for k in (
        "chgnet", "ase", "torch", "torch-sim-atomistic", "numpy", "pymatgen",
        "scipy", "mdtraj", "h5py", "pandas", "matplotlib", "tqdm")}
    try:
        versions["pymatgen-core"] = importlib.metadata.version("pymatgen-core")
    except importlib.metadata.PackageNotFoundError:
        pass  # Older pymatgen versions packaged the core directly.
    sha = file_sha256(ref)
    info = dict(
        system=SYSTEM, reference_sha256=sha, public_reference=sha == PUBLIC_SHA256,
        original_script_sha256=file_sha256(SCRIPT),
        device=device, python=platform.python_version(),
        packages=versions,
        predictions=predictions, force_control=control, states=states, archived=archive,
        scoring=results, score_atol_pp=SCORE_ATOL_PP,
        paired_scores_pass=all(v["passed"] for v in results.values()),
        cli_minus_paper_run_pp={k: results["cli"]["current"][k] - results["paper"]["current"][k]
                                for k in KEYS},
    )
    write_json(output / "validation.json", info)
    write_report(info, output)
    return info["paired_scores_pass"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"])
    parser.add_argument("--analyze-only", action="store_true",
                        help="Check existing runs and regenerate scores and diagnostics without running MD")
    parser.add_argument("--report-dir", type=Path, help="New report directory (default: OUTPUT/analysis)")
    args = parser.parse_args()
    root = args.output_dir.expanduser().resolve()
    output = args.report_dir.expanduser().resolve() if args.report_dir else root / "analysis"
    if output == root or (output.is_relative_to(root) and output.relative_to(root).parts[0]
                          in {"paper", "cli", "force_control.json", "cli-predictions.json", "paper-predictions.json"}):
        parser.error("Choose a separate report directory outside the MD inputs")
    if output.exists():
        parser.error("Use --report-dir to choose a new directory so saved checks are preserved")
    if args.analyze_only:
        if not (root / "cli/run.json").is_file():
            parser.error("Choose an existing validation run with --output-dir")
    else:
        generate(root, args.device)
    # The original V2 tables store absolute paths to the exported spectra.
    output.mkdir(parents=True, exist_ok=False)
    passed = analyze(root, output, args.device)
    print(f"Same-trajectory checks {'passed' if passed else 'failed'}. See {output / 'report.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
