# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch-sim-atomistic[vesin]==0.6.1",
#   "tensorpotential==0.5.7.2",
#   "ase>=3.26",
#   "torch",
#   "nvidia-cuda-nvcc-cu12==12.8.*",
#   "tf-keras==2.19.*",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu128" }
#
# [tool.uv]
# override-dependencies = ["tensorflow>=2.17,<2.20"]
# ///
"""Eager force-only TorchSim NVT production MD — grace-oam.

GraceModel bridges a reconstructed TensorFlow eager model into torch-sim:
neighbor list and bond vectors are built in torch and tensors cross via DLPack.
The Python TensorPotential model evaluates energy and forces eagerly, without
building a virial branch. The SavedModel is used only for input metadata and validation. Each system is cross-checked against the stock TPCalculator
before its run.

Per-system MD parameters come from paper_v2_configs/data/ref-trajs/md_metadata.json, which
records how each reference AIMD was run. The trajectory is saved as HDF5
with positions and velocities:

    <OUT_ROOT>/<system>/nvt_grace-oam-force-only-eager.h5

Run:  uv run md_grace_oam_force_only_eager.py
"""

import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pt_water import initial_structure, initialize_md


def supervise_systems():
    """Keep native TensorFlow/CUDA crashes local to one model/system."""
    repo = Path(__file__).resolve().parents[3]
    metadata = json.loads(
        (repo / "paper_v2_configs/data/ref-trajs/md_metadata.json").read_text()
    )
    output = repo / "paper_v2_configs/data/mlip-trajs-torchsim-eager"
    model_name = "grace-oam-force-only-eager"
    for name, meta in metadata.items():
        marker = output / name / f"md_timing_{model_name}.csv"
        if marker.exists():
            print(f"[{model_name}] {name}: output exists, skipping", flush=True)
            continue
        if not initial_structure(meta).is_file():
            print(f"[{model_name}] {name}: init file missing, skipping", flush=True)
            continue
        print(f"[{model_name}] {name}: starting isolated worker", flush=True)
        env = dict(os.environ, GRACE_MD_SYSTEM=name, PYTHONUNBUFFERED="1")
        result = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env)
        if result.returncode in (-2, -15, 130, 143):
            raise SystemExit(128 - result.returncode if result.returncode < 0 else result.returncode)
        if result.returncode:
            print(
                f"[{model_name}] {name}: FAILED (worker exit {result.returncode}), skipping",
                flush=True,
            )
            # Match the existing Python-exception failure marker convention.
            # Do not overwrite a completed timing file if shutdown failed.
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch(exist_ok=True)
    print(f"[{model_name}] done.", flush=True)


# Start workers before importing either GPU runtime: a native abort cannot be
# caught by Python, and the supervisor must remain independent of CUDA state.
if __name__ == "__main__" and "GRACE_MD_SYSTEM" not in os.environ:
    try:
        supervise_systems()
    except KeyboardInterrupt:
        raise SystemExit(130)
    raise SystemExit(0)

import torch

# no TF32, no autotuned kernels
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
# TensorPotential 0.5.7.2's eager fp32 path is not numerically consistent with
# its exported XLA model when oneDNN graph rewrites are enabled.
if os.environ.get("TF_ENABLE_ONEDNN_OPTS", "0") != "0":
    raise RuntimeError("GRACE eager inference requires TF_ENABLE_ONEDNN_OPTS=0")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)  # else TF takes all VRAM from torch
tf.config.experimental.enable_tensor_float_32_execution(False)

import torch_sim as ts
from ase.data import atomic_numbers as ASE_Z
from ase.io import read
from tensorflow.experimental import dlpack as tf_dlpack
from tensorpotential.calculator import TPCalculator
from torch.utils import dlpack as torch_dlpack
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import vesin_nl_ts
from torch_sim.transforms import compute_cell_shifts

"""Reconstruct GRACE Python instructions for genuine TensorFlow eager inference.

This does not invoke a SavedModel graph, tf.function, or XLA during inference.
GRACE-MP deliberately remains on its stress-pruned XLA SavedModel path because
its public artifact lacks the Python model definition required here.
"""

import os
from pathlib import Path


def load_eager_grace(family):
    import tensorflow as tf
    from tensorpotential.instructions.base import load_instructions
    from tensorpotential.tpmodel import TPModel

    if family != "grace_oam":
        raise ValueError("Only GRACE-OAM has the artifacts required for eager inference")
    artifact = "GRACE-2L-OMAT-large-ft-AM"
    cache = Path(os.environ.get("GRACE_CACHE", Path.home() / ".cache/grace"))
    root = cache / "checkpoints" / artifact
    potential = Path(os.environ.get("GRACE_OAM_POTENTIAL", root / "model-single.yaml"))
    checkpoint = Path(os.environ.get(
        "GRACE_OAM_CHECKPOINT", root / "checkpoint-single-fp32",
    ))
    if not potential.is_file() or not Path(str(checkpoint) + ".index").is_file():
        raise FileNotFoundError(
            f"True eager {artifact} needs its Python instruction YAML and matching "
            f"fp32 checkpoint. Set GRACE_OAM_POTENTIAL and GRACE_OAM_CHECKPOINT "
            f"(checkpoint prefix without .index). Looked for "
            f"{potential} and {checkpoint}.index. A SavedModel is not an eager fallback."
        )
    model = TPModel(load_instructions(str(potential)))
    model.build(tf.float32)
    status = tf.train.Checkpoint(model=model).read(str(checkpoint))
    status.assert_existing_objects_matched()
    status.expect_partial()  # Training step/optimizer are intentionally unused.

    def compute(input_data):
        from tensorpotential import constants as C
        from tensorpotential.tpmodel import execute_instructions

        if not tf.executing_eagerly():
            raise RuntimeError("GRACE eager inference was called inside a traced graph")
        data = dict(input_data)
        # Match TensorPotential's single-structure force convention exactly,
        # but never construct its virial reduction.
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(data[C.BOND_VECTOR])
            execute_instructions(data, model.instructions, training=False)
            atomic_energy = tf.reshape(data[C.PREDICT_ATOMIC_ENERGY], [-1, 1])
        pair_forces = -tape.gradient(atomic_energy, data[C.BOND_VECTOR])
        n_atoms = tf.reshape(data[C.N_ATOMS_BATCH_TOTAL], [])
        forces = tf.math.unsorted_segment_sum(
            pair_forces, data[C.BOND_IND_J], n_atoms
        ) - tf.math.unsorted_segment_sum(pair_forces, data[C.BOND_IND_I], n_atoms)
        return {
            "total_energy": tf.reduce_sum(atomic_energy, axis=0, keepdims=True),
            "total_f": forces,
        }

    return compute
"""Shared production-MD loop for TorchSim model runners."""

import csv
import json
import time
from pathlib import Path

import torch
import torch_sim as ts
from ase.io import read


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
METADATA_FILE = REPO / "paper_v2_configs" / "data" / "ref-trajs" / "md_metadata.json"
OUT_ROOT = REPO / "paper_v2_configs" / "data" / "mlip-trajs-torchsim-eager"

CHAIN_LENGTH = 1
CHAIN_STEPS = 1
SY_STEPS = 3
SEED = 42
STATE_DTYPE = torch.float32


def run_torchsim_md(
    model_name: str,
    model,
    engine: str,
    *,
    require_stress_disabled: bool = True,
    warmup: bool = True,
    state_dtype: torch.dtype = STATE_DTYPE,
    validate=None,
) -> None:
    """Run the catalog's matched NVT workload for one TorchSim model."""
    metadata = json.loads(METADATA_FILE.read_text())
    device = torch.device("cuda")

    if require_stress_disabled and model.compute_stress:
        raise ValueError(f"{model_name} still reports compute_stress=True")

    for name, meta in metadata.items():
        if os.environ.get("GRACE_MD_SYSTEM", name) != name:
            continue
        out_dir = OUT_ROOT / name
        out_h5 = out_dir / f"nvt_{model_name}.h5"
        out_csv = out_dir / f"md_timing_{model_name}.csv"
        if out_csv.exists():
            print(f"[{model_name}] {name}: output exists, skipping")
            continue

        try:
            init_file = initial_structure(meta)
            if not init_file.is_file():
                print(f"[{model_name}] {name}: init file missing, skipping ({init_file})")
                continue

            temp_k = float(meta["temperature"])
            dt_fs = float(meta["timestep"])
            tau_fs = float(meta["thermostat_coupling_constant"])
            thermostat = meta["thermostat_type"]
            stride = int(meta["position_print_stride"] or 1)
            trajectory_length_ps = float(meta["trajectory_length_ps"])
            n_steps = round(trajectory_length_ps * 1000.0 / dt_fs)

            if thermostat == "Langevin":
                integrator = ts.Integrator.nvt_langevin
                init_kwargs = {}
                step_kwargs = {"gamma": 1000.0 / tau_fs}
            elif thermostat == "Nose-Hoover":
                integrator = ts.Integrator.nvt_nose_hoover
                init_kwargs = {
                    "tau": tau_fs / 1000.0,
                    "chain_length": CHAIN_LENGTH,
                    "chain_steps": CHAIN_STEPS,
                    "sy_steps": SY_STEPS,
                }
                step_kwargs = {}
            else:
                integrator = ts.Integrator.nvt_vrescale
                init_kwargs = {}
                step_kwargs = {"tau": tau_fs / 1000.0}

            atoms0 = read(init_file, index=0)
            out_dir.mkdir(parents=True, exist_ok=True)

            state, integrator, init_kwargs = initialize_md(
                atoms0, name, meta, device, state_dtype, SEED, integrator, init_kwargs,
            )

            # Uniform policy: exactly one force/energy evaluation on the initial
            # state, outside the timed region, without changing the MD state.
            if warmup:
                # A validation call already evaluates the production model once.
                # Use it as that system's warmup rather than evaluating twice.
                if validate is not None:
                    validate(atoms0)
                else:
                    model(state)
                torch.cuda.synchronize()

            print(
                f"[{model_name}] {name}: T={temp_k:.0f} K, dt={dt_fs} fs, "
                f"{thermostat} tau={tau_fs} fs, {n_steps} steps, "
                f"{len(atoms0)} atoms, stride {stride}"
            )
            torch.cuda.synchronize()
            start = time.perf_counter()

            ts.integrate(
                system=state,
                model=model,
                integrator=integrator,
                n_steps=n_steps,
                temperature=temp_k,
                timestep=dt_fs / 1000.0,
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
            elapsed = time.perf_counter() - start

            with out_csv.open("w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "calculator", "system", "temperature_K", "n_steps",
                        "time_step_fs", "thermostat", "tau_fs", "record_interval",
                        "elapsed_seconds", "seconds_per_step", "engine", "seed",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "calculator": model_name,
                        "system": name,
                        "temperature_K": temp_k,
                        "n_steps": n_steps,
                        "time_step_fs": dt_fs,
                        "thermostat": thermostat,
                        "tau_fs": tau_fs,
                        "record_interval": stride,
                        "elapsed_seconds": f"{elapsed:.2f}",
                        "seconds_per_step": f"{elapsed / n_steps:.6f}",
                        "engine": engine,
                        "seed": SEED,
                    }
                )
            print(
                f"[{model_name}] {name}: saved {out_h5} "
                f"({elapsed:.1f} s, {elapsed / n_steps * 1e3:.2f} ms/step)"
            )
        except Exception as exc:
            print(f"[{model_name}] {name}: FAILED ({type(exc).__name__}: {exc})")
            # A zero-byte timing CSV marks this model/system as failed.
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                out_csv.write_bytes(b"")
            except OSError as marker_error:
                print(f"[{model_name}] {name}: could not write failure CSV: {marker_error}")
            continue

    print(f"[{model_name}] done.")

FAR_AWAY = 52.0  # fake bond vector component, beyond any cutoff


class GraceModel(ModelInterface):
    """TorchSim interface to GRACE eager inference via DLPack."""

    def __init__(self, model, device=None, dtype=torch.float32,
                 compute_stress=False, pad_fraction=0.05):
        super().__init__()
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self._pad_fraction = pad_fraction
        self._bond_buckets = []

        self._calc = model
        if len(model.models) != 1:
            raise ValueError("GRACE ensembles are not supported, pass a single model")
        self._tp = model.models[0]
        if compute_stress:
            raise ValueError("This eager runner supports energy and forces only")
        self._compute = load_eager_grace("grace_oam")

        specs = self._tp.signatures["serving_default"].structured_input_signature[1]
        self._data_keys = set(model.data_keys)
        self._tf_float = specs["bond_vector"].dtype
        self._torch_float = (torch.float64 if self._tf_float == tf.float64
                             else torch.float32)
        self._cutoff = float(model.cutoff)

        # artifact element map as a Z-indexed lookup table
        z_to_mu = torch.full((119,), -1, dtype=torch.int32, device=self._device)
        for sym, mu in model.element_map.items():
            z_to_mu[ASE_Z[sym]] = mu
        self._z_to_mu = z_to_mu

        print(f"[grace-torchsim] cutoff {self._cutoff} A, graph dtype "
              f"{self._tf_float.name}, {len(model.element_map)} elements")

    def _bucket(self, n_bonds):
        # Keep the original bridge padding policy for comparable inputs
        for bound in self._bond_buckets:
            if bound >= n_bonds:
                return bound
        bound = max(256, math.ceil(n_bonds * (1.0 + self._pad_fraction)))
        self._bond_buckets.append(bound)
        self._bond_buckets.sort()
        return bound

    def forward(self, state, **_kwargs):
        if int(state.system_idx[-1]) != 0:
            raise ValueError("GraceModel handles one system per state")
        pos = state.positions.detach()
        cell = state.row_vector_cell.detach()
        n_real = pos.shape[0]
        dev = pos.device

        # TPCalculator turns isolated ASE structures into a sufficiently large
        # periodic cell before building its neighbour list.  Do the same here;
        # Vesin otherwise sees a non-periodic zero-cell molecule.
        nl_cell, nl_pbc = cell, state.pbc
        if not bool(state.pbc.any()):
            extent = torch.linalg.vector_norm(pos - pos[0], dim=1).max()
            side = 2.0 * (extent + self._cutoff)
            nl_cell = torch.eye(3, dtype=pos.dtype, device=dev).unsqueeze(0) * side
            nl_pbc = torch.ones_like(state.pbc)
        mapping, sys_map, unit_shifts = vesin_nl_ts(
            pos, nl_cell, nl_pbc, self._cutoff, state.system_idx)
        shifts = compute_cell_shifts(nl_cell, unit_shifts, sys_map)
        ind_i, ind_j = mapping[0], mapping[1]
        bond_vector = pos[ind_j] - pos[ind_i] + shifts

        atomic_mu = self._z_to_mu[state.atomic_numbers]
        if bool((atomic_mu < 0).any()):
            raise ValueError("structure contains elements outside the model's element map")

        # Match TensorPotential's padding: only atoms with no real neighbours
        # get a far-away bond; all remaining padded bonds are fake-to-fake.
        fake = n_real
        has_neighbour = torch.zeros(n_real, dtype=torch.bool, device=dev)
        has_neighbour[ind_i] = True
        isolated = torch.arange(n_real, device=dev)[~has_neighbour]
        n_bonds = ind_i.shape[0] + isolated.shape[0]
        n_fill = self._bucket(n_bonds) - n_bonds
        ind_i_p = torch.cat([ind_i, isolated,
                             torch.full((n_fill,), fake, device=dev)])
        ind_j_p = torch.cat([ind_j, torch.zeros_like(isolated),
                             torch.full((n_fill,), fake, device=dev)])
        atomic_mu_p = torch.cat([atomic_mu, atomic_mu[:1]])
        pad_vec = torch.full((isolated.shape[0] + n_fill, 3), FAR_AWAY,
                             dtype=self._torch_float, device=dev)
        bond_vector_p = torch.cat([bond_vector.to(self._torch_float), pad_vec])

        feed = {
            "atomic_mu_i": atomic_mu_p,
            "bond_vector": bond_vector_p,
            "ind_i": ind_i_p.to(torch.int32),
            "ind_j": ind_j_p.to(torch.int32),
            "mu_i": atomic_mu_p[ind_i_p],
            "mu_j": atomic_mu_p[ind_j_p],
        }

        if dev.type == "cuda":
            torch.cuda.synchronize()  # TF reads on its own stream, no implicit ordering
        tf_feed = {k: tf_dlpack.from_dlpack(torch_dlpack.to_dlpack(v.contiguous()))
                   for k, v in feed.items() if k in self._data_keys}
        tf_feed["batch_tot_nat"] = tf.constant(n_real + 1, dtype=tf.int32)
        tf_feed["batch_tot_nat_real"] = tf.constant(n_real, dtype=tf.int32)
        missing = self._data_keys - set(tf_feed)
        if missing:
            raise ValueError(f"artifact wants unsupported input keys: {sorted(missing)}")

        out = self._compute({k: tf_feed[k] for k in self._data_keys})

        # TF's to_dlpack drains its compute stream: outputs are materialized
        energy = torch.from_dlpack(tf_dlpack.to_dlpack(out["total_energy"]))
        forces = torch.from_dlpack(tf_dlpack.to_dlpack(out["total_f"]))
        results = {
            "energy": energy.reshape(-1)[:1].to(device=dev, dtype=self._dtype),
            "forces": forces[:n_real].to(device=dev, dtype=self._dtype).clone(),
        }
        return results

    def validate(self, atoms, energy_atol_per_atom=1e-4, force_atol=1e-3):
        """Cross-check this bridge against the stock TPCalculator host path."""
        state = ts.initialize_state(atoms.copy(), self.device, self.dtype)
        out = self(state)
        ref = atoms.copy()
        ref.calc = self._calc
        de = abs(out["energy"].item() - ref.get_potential_energy()) / len(atoms)
        df = float((torch.from_numpy(ref.get_forces()).to(out["forces"])
                    - out["forces"]).abs().max())
        if de > energy_atol_per_atom or df > force_atol:
            raise RuntimeError(
                f"bridge disagrees with TPCalculator: |dE|/atom={de:.2e} eV, "
                f"max|dF|={df:.2e} eV/A")
        return de, df


def main():
    # settings
    MODEL_NAME = "grace-oam-force-only-eager"
    HERE = Path(__file__).resolve().parent
    REPO = HERE.parents[2]
    METADATA_FILE = REPO / "paper_v2_configs" / "data" / "ref-trajs" / "md_metadata.json"
    OUT_ROOT = REPO / "paper_v2_configs" / "data" / "mlip-trajs-torchsim-eager"
    MODEL_PATH = REPO / "paper_v2_configs" / "data" / "models" / "GRACE-2L-OMAT-large-ft-AM-fp32"

    CHAIN_LENGTH = 1              # Nose-Hoover chain settings, as in the ASE benchmark
    CHAIN_STEPS = 1
    SY_STEPS = 3
    SEED = 42                     # Maxwell-Boltzmann velocity seed
    STATE_DTYPE = torch.float32
    VALIDATE_ONLY = os.environ.get("VALIDATE_ONLY") == "1"

    device = torch.device("cuda")

    # model
    # the fp32 artifact used by the ASE benchmark; the official checkpoint is already fp32
    if not MODEL_PATH.is_dir():
        import glob
        from types import SimpleNamespace
        from tensorpotential.calculator.foundation_models import get_or_download_checkpoint
        from tensorpotential.scripts.grace_utils import cast_model
        ckpt_dir = get_or_download_checkpoint("GRACE-2L-OMAT-large-ft-AM")
        ckpt = glob.glob(os.path.join(ckpt_dir, "*.index"))[0].removesuffix(".index")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        os.chdir(MODEL_PATH.parent)
        cast_model(SimpleNamespace(potential=os.path.join(ckpt_dir, "model.yaml"),
                                   checkpoint_path=ckpt, output_suffix="-fp32",
                                   curr="fp32", to="fp32"))
        os.replace("casted_model", MODEL_PATH.name)
        os.chdir(HERE)
    model = GraceModel(
        model=TPCalculator(str(MODEL_PATH), float_dtype="float32"),
        device=device, dtype=STATE_DTYPE, compute_stress=False,
    )

    run_torchsim_md(MODEL_NAME, model, "torch-sim-0.6.1+tf-eager-dlpack-force-only", validate=model.validate)


if __name__ == "__main__":
    main()
