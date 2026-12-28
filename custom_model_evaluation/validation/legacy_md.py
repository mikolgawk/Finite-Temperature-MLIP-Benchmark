"""Run the original CHGNet production script on one system in an isolated tree."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

V2 = Path(__file__).resolve().parents[2] / "paper_v2_configs"
SCRIPT = V2 / "md_eager/md_chgnet_force_only.py"
SYSTEM = "bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP"
NAME = "chgnet-force-only"


def runner_source(device: str) -> str:
    source = SCRIPT.read_text()
    if device == "cpu":
        selection = ('    if not torch.cuda.is_available():\n'
                     '        raise SystemExit("CHGNet production runs require a CUDA-capable PyTorch device")\n\n'
                     '    device = "cuda:0"')
        if source.count(selection) != 1:
            raise RuntimeError("The V2 device selection changed. Review CPU replay before running.")
        return source.replace(selection, '    device = "cpu"')
    if device != "cuda:0":
        raise ValueError("Expected cpu or cuda:0")
    return source


def run_original(reference: Path, directory: Path, device: str) -> Path:
    """Change only the device selection in the staged runner for a CPU replay."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Choose a new or empty directory for the original runner: {directory}")
    metadata = Path("data/ref-trajs/md_metadata.json")
    meta = json.loads((V2 / metadata).read_text())[SYSTEM]
    meta["initfile_path"] = str(reference.resolve(strict=True))
    target = directory / metadata
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({SYSTEM: meta}, indent=2) + "\n")
    shutil.copyfile(V2 / "pt_water.py", directory / "pt_water.py")
    runner = directory / "md_eager" / SCRIPT.name
    runner.parent.mkdir()
    runner.write_text(runner_source(device))

    log = directory / "run.log"
    with log.open("w") as stream:
        proc = subprocess.run([sys.executable, str(runner)], cwd=directory, stdout=stream,
                              stderr=subprocess.STDOUT, env=dict(os.environ, TQDM_MININTERVAL="10"))
    trajectory = directory / "data/mlip-trajs-ase-eager" / SYSTEM / f"nvt_{NAME}-ase.h5"
    if proc.returncode or not trajectory.is_file():
        raise RuntimeError(f"Original MD did not complete. Inspect {log}")
    return trajectory
