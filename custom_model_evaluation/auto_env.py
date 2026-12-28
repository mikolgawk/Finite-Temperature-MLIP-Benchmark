"""Optional uv bootstrap for built-in ASE models. Keep the launcher stdlib-only."""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from .presets import PACKAGES, PRESETS


PYTHON = "3.12"
BASE = (PACKAGES["emt"], "numpy>=1.26", "h5py>=3.11", "pandas>=2.2",
        "scipy>=1.13", "mdtraj>=1.10", "matplotlib>=3.8")
SCRIPT = Path(__file__).resolve().parents[1] / "benchmark.py"


def environment(model, device):
    """Keep a separate environment per family and wheel backend, independent of weights."""
    family = PRESETS[model][0]
    if device == "cpu":
        backend = "cpu"
    elif re.fullmatch(r"cuda(?::[0-9]+)?", device):
        backend = "cu128"
    else:
        raise ValueError("--auto-env supports --device cpu or cuda[:N]. For other devices use your own environment.")
    packages = list(BASE)
    if family != "emt":
        packages.extend(("torch==2.8.0", PACKAGES[family]))
    if family == "mattersim":
        packages.extend(("torchvision==0.23.0", "torchaudio==2.8.0"))
    spec = dict(python=PYTHON, platform=sys.platform, machine=platform.machine(),
                family=family, backend=backend, requirements=packages)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = Path(os.environ.get("DYNAMAT_ENV_DIR") or cache / "dyna-mat/envs").expanduser().resolve()
    return root / f"{family}-{backend}-{key}", spec


def _clean_environment():
    # Preserve provider caches, proxy settings, accelerator selection and UV_OFFLINE.
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX",
                "UV_SYSTEM_PYTHON", "UV_PYTHON", "UV_PROJECT_ENVIRONMENT", "UV_VENV_CLEAR",
                "UV_TARGET", "UV_PREFIX", "UV_CONFIG_FILE", "UV_PROJECT", "UV_WORKING_DIR",
                "UV_OVERRIDE", "UV_EXCLUDE", "UV_TORCH_BACKEND", "UV_SYSTEM_SITE_PACKAGES"):
        env.pop(key, None)
    return env


def prepare(directory, spec, env):
    """Serialize first use and retry unfinished installs without relocating the venv."""
    if os.name != "posix":
        raise RuntimeError("Run --auto-env in Linux or WSL, or use your own environment.")
    import fcntl

    python = directory / "bin/python"  # Resolving this symlink would run the base interpreter.
    ready = directory / ".dyna-mat-ready"
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = directory / ".dyna-mat-env"
        if directory.is_symlink() or (directory.exists() and any(directory.iterdir()) and not marker.is_file()):
            raise ValueError(f"Unrecognized environment at {directory}. Set DYNAMAT_ENV_DIR to a new directory.")
        if (ready.is_file() and python.is_file() and (directory / "pyvenv.cfg").is_file()
                and ready.read_text() == json.dumps(spec, sort_keys=True)):
            print(f"Reusing environment {directory}", flush=True)
            return python

        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("Install uv and add it to PATH for --auto-env. See docs/installation.md.")
        print(f"Preparing Python {PYTHON} for {spec['family']} ({spec['backend']}) in {directory}", flush=True)
        directory.mkdir(exist_ok=True)
        marker.touch()
        # A failed repair must never look successful once uv recreates bin/python.
        ready.unlink(missing_ok=True)
        create = [uv, "venv", "--no-config", "--quiet", "--allow-existing", "--python", PYTHON, str(directory)]
        install = [uv, "pip", "install", "--no-config", "--quiet", "--python", str(python)]
        if spec["family"] != "emt":
            install += ["--torch-backend", spec["backend"]]
        try:
            subprocess.run(create, env=env, check=True)
            subprocess.run([*install, *spec["requirements"]], env=env, check=True)
            subprocess.run([uv, "pip", "check", "--no-config", "--quiet", "--python", str(python)],
                           env=env, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("uv could not prepare the model environment. Check the error above, "
                               "then rerun the same command to retry.") from exc
        ready.write_text(json.dumps(spec, sort_keys=True))
    return python


def launch(args, argv):
    """Return the worker's exit code, or None inside the selected Python environment."""
    directory, spec = environment(args.model, args.device)
    worker = os.environ.pop("_DYNAMAT_WORKER", None)
    if worker is not None:
        if worker != str(directory) or Path(sys.prefix) != directory:
            raise RuntimeError("uv did not start the requested benchmark environment")
        if spec["backend"] == "cu128":
            import torch
            index = int(args.device.partition(":")[2] or 0)
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise ValueError(f"{args.device} is unavailable. Check CUDA visibility or use --device cpu.")
        packages = sorted((p.name, p.version) for p in metadata.distributions())
        args.environment = dict(python=platform.python_version(), backend=spec["backend"],
                                packages=dict(packages))
        return None

    env = _clean_environment()
    python = prepare(directory, spec, env)
    env.update(_DYNAMAT_WORKER=str(directory), VIRTUAL_ENV=str(directory),
               PATH=str(python.parent) + os.pathsep + env.get("PATH", ""))
    # Use the original argument vector and cwd, including relative paths with spaces.
    return subprocess.run([str(python), str(SCRIPT), *argv], env=env).returncode
