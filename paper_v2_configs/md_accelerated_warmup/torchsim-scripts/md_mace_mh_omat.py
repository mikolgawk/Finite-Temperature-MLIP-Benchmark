# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "torch-sim-atomistic[mace,vesin]==0.6.1",
#   "ase>=3.26",
#   "torch",
#   "cuequivariance-torch>=0.4",
#   "cuequivariance-ops-torch-cu12",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
# ///
"""TorchSim NVT production MD — mace-mh-omat.

Per-system MD parameters come from paper_v2_configs/data/ref-trajs/md_metadata.json, which
records how each reference AIMD was run. The trajectory is saved as HDF5
with positions and velocities:

    <OUT_ROOT>/<system>/nvt_mace-mh-omat-compile.h5

Run:  uv run md_mace_mh_omat.py
"""

import csv
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pt_water import initial_structure, initialize_md

import torch

# no TF32, no autotuned kernels
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

import torch_sim as ts
from ase.io import read

from mace.calculators import mace_mp
from torch_sim.models.mace import MaceModel
from torch_sim.neighbors import vesin_nl_ts

# settings
MODEL_NAME = "mace-mh-omat-compile"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
METADATA_FILE = REPO / "paper_v2_configs" / "data" / "ref-trajs" / "md_metadata.json"
OUT_ROOT = REPO / "paper_v2_configs" / "data" / "mlip-trajs-torchsim-accelerated-warmup"

CHAIN_LENGTH = 1              # Nose-Hoover chain settings, as in the ASE benchmark
CHAIN_STEPS = 1
SY_STEPS = 3
ACCELERATION = True           # cuEquivariance fused CUDA kernels for MACE
COMPILE_MODE = "reduce-overhead"  # torch.compile + CUDA graphs around the CuEq model
SEED = 42                     # Maxwell-Boltzmann velocity seed
STATE_DTYPE = torch.float32

device = torch.device("cuda")

# model
# mh-1 with the omat_pbe head
model = MaceModel(
    model=mace_mp(model="mh-1", return_raw_model=True, default_dtype="float32"),
    device=device, dtype=torch.float32, compute_forces=True, compute_stress=False,
    head="omat_pbe",
    enable_cueq=ACCELERATION,
    compile_mode=COMPILE_MODE,
    neighbor_list_fn=vesin_nl_ts,  # default NVIDIA NL overflows on dense fluids like H at 1050 K
)

# NVT MD loop, one entry per system in the metadata file
METADATA = json.loads(METADATA_FILE.read_text())

for name, meta in METADATA.items():
    # Match the five molecular crystals excluded by system_filters.py.
    if name.split("_", 1)[0].lower() in {
        "anthracene", "naphthalene", "pentacene", "picene", "tetracene",
    }:
        print(f"[{name}] molecular crystal, skipping")
        continue

    out_dir = OUT_ROOT / name
    out_h5 = out_dir / f"nvt_{MODEL_NAME}.h5"
    out_csv = out_dir / f"md_timing_{MODEL_NAME}.csv"
    if out_csv.exists():
        print(f"[{MODEL_NAME}] {name}: output exists, skipping")
        continue

    try:
        init_file = initial_structure(meta)
        if not init_file.is_file():
            print(f"[{MODEL_NAME}] {name}: init file missing, skipping ({init_file})")
            continue

        temp_k = float(meta["temperature"])
        dt_fs = float(meta["timestep"])                        # timestep_units: fs
        tau_fs = float(meta["thermostat_coupling_constant"])   # coupling units: fs
        thermostat = meta["thermostat_type"]
        stride = int(meta["position_print_stride"] or 1)
        trajectory_length_ps = float(meta["trajectory_length_ps"])
        n_steps = round(trajectory_length_ps * 1000.0 / dt_fs)

        if thermostat == "Langevin":
            integrator = ts.Integrator.nvt_langevin
            init_kwargs = {}
            step_kwargs = {"gamma": 1000.0 / tau_fs}           # 1/tau, in ps^-1
        elif thermostat == "Nose-Hoover":
            integrator = ts.Integrator.nvt_nose_hoover
            init_kwargs = {"tau": tau_fs / 1000.0,             # ps
                           "chain_length": CHAIN_LENGTH,
                           "chain_steps": CHAIN_STEPS, "sy_steps": SY_STEPS}
            step_kwargs = {}
        elif thermostat.lower().startswith("velocity"):        # velocity rescaling, Bussi CSVR
            integrator = ts.Integrator.nvt_vrescale
            init_kwargs = {}
            step_kwargs = {"tau": tau_fs / 1000.0}             # ps
        else:
            raise SystemExit(f"{name}: unknown thermostat type {thermostat!r} in metadata")

        atoms0 = read(init_file, index=0)                      # reference frame 0
        out_dir.mkdir(parents=True, exist_ok=True)

        state, integrator, init_kwargs = initialize_md(
            atoms0, name, meta, device, STATE_DTYPE, SEED, integrator, init_kwargs,
        )

        # One untimed energy/force evaluation per system, without advancing MD.
        model(state)
        torch.cuda.synchronize()

        print(f"[{MODEL_NAME}] {name}: T={temp_k:.0f} K, dt={dt_fs} fs, {thermostat} "
              f"tau={tau_fs} fs, {n_steps} steps, {len(atoms0)} atoms, stride {stride}")
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        ts.integrate(
            system=state,
            model=model,
            integrator=integrator,
            n_steps=n_steps,
            temperature=temp_k,                  # Kelvin
            timestep=dt_fs / 1000.0,             # picoseconds, torch-sim metal units
            init_kwargs=init_kwargs,
            trajectory_reporter={
                "filenames": [str(out_h5)],
                "state_frequency": stride,
                "state_kwargs": {"save_velocities": True, "save_forces": False},
            },
            pbar=True,
            **step_kwargs,
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["calculator", "system", "temperature_K",
                                                   "n_steps", "time_step_fs", "thermostat",
                                                   "tau_fs", "record_interval",
                                                   "elapsed_seconds", "seconds_per_step",
                                                   "engine", "seed"])
            writer.writeheader()
            writer.writerow({"calculator": MODEL_NAME, "system": name,
                             "temperature_K": temp_k, "n_steps": n_steps,
                             "time_step_fs": dt_fs, "thermostat": thermostat,
                             "tau_fs": tau_fs, "record_interval": stride,
                             "elapsed_seconds": f"{elapsed:.2f}",
                             "seconds_per_step": f"{elapsed / n_steps:.6f}",
                             "engine": (f"torch-sim-0.6.1{'+cueq' if ACCELERATION else ''}"
                                        f"+compile-{COMPILE_MODE}"), "seed": SEED})
        print(f"[{MODEL_NAME}] {name}: saved {out_h5} "
              f"({elapsed:.1f} s, {elapsed / n_steps * 1e3:.2f} ms/step)")
    except Exception as exc:
        print(f"[{MODEL_NAME}] {name}: FAILED ({type(exc).__name__}: {exc})")
        # A zero-byte timing CSV marks this model/system as failed.
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_csv.write_bytes(b"")
        except OSError as marker_error:
            print(f"[{MODEL_NAME}] {name}: could not write failure CSV: {marker_error}")

print(f"[{MODEL_NAME}] done.")
