# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "tqdm>=4.66",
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torchsim_rmse import run_rmse, early_cli
early_cli(__file__)

"""Evaluate reference energy/force RMSE with the matching TorchSim MD model."""

import csv
import json
import math
import os
import time
from pathlib import Path

import torch

# no TF32, no autotuned kernels
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
# TensorPotential 0.5.7.2's compiled fp32 path is not numerically consistent with
# its exported XLA model when oneDNN graph rewrites are enabled.
if os.environ.get("TF_ENABLE_ONEDNN_OPTS", "0") != "0":
    raise RuntimeError("GRACE compiled inference requires TF_ENABLE_ONEDNN_OPTS=0")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

_tf_gpus = tf.config.list_physical_devices("GPU")
if not tf.test.is_built_with_cuda() or not _tf_gpus:
    import platform
    raise RuntimeError(
        "GRACE TorchSim requires CUDA-enabled TensorFlow as well as PyTorch: "
        f"architecture={platform.machine()}, TensorFlow={tf.__version__}, "
        f"built_with_cuda={tf.test.is_built_with_cuda()}, GPUs={_tf_gpus}. "
        "On GH200/ARM64, check that uv has not installed a CPU-only TensorFlow "
        "wheel. Use a compatible CUDA-enabled ARM64 TensorFlow build and ensure "
        "the GPU is visible inside the job."
    )
for _gpu in _tf_gpus:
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

# Embedded implementation: this runner has no local helper imports.
def prune_grace_stress(restored_compute):
    """Return a callable that computes only total energy and atomic forces.

    GRACE SavedModels expose one XLA-compiled ``compute`` function whose normal
    output dictionary also contains virial, atomic-energy, and pair-force
    tensors. Selecting two entries after calling that function is too late to
    avoid those output branches. TensorFlow's graph-pruning machinery instead
    traces backwards from just the two outputs required by NVT MD.

    This uses TensorFlow internals, so fail loudly if the pinned TensorFlow API
    or the GRACE artifact layout changes rather than silently benchmarking the
    unpruned graph.
    """
    import tensorflow as tf
    from tensorflow.python.eager.wrap_function import VariableHolder, WrappedFunction

    concrete_functions = restored_compute.concrete_functions
    if len(concrete_functions) != 1:
        raise RuntimeError(
            f"Expected one GRACE compute graph, found {len(concrete_functions)}"
        )
    concrete = concrete_functions[0]
    outputs = tf.nest.pack_sequence_as(concrete.structured_outputs, concrete.outputs)
    required = {"total_energy", "total_f"}
    if not required.issubset(outputs) or "virial" not in outputs:
        raise RuntimeError(
            f"Unexpected GRACE outputs: {sorted(outputs)}"
        )

    # WrappedFunction.prune works for this SavedModel wrapper but expects the
    # holder attribute normally installed by tf.compat.v1.wrap_function. All
    # model variables remain existing external captures; no variables are made.
    concrete._variable_holder = VariableHolder()  # noqa: SLF001
    pruned = WrappedFunction.prune(
        concrete,
        feeds=concrete.inputs,
        fetches={name: outputs[name] for name in sorted(required)},
        name="grace_energy_forces",
        input_signature=concrete.structured_input_signature,
    )
    # prune() does not propagate function attributes. Re-wrap the reduced graph
    # with the original XLA attributes so this remains the same compiled
    # inference workload rather than falling back to uncompiled TensorFlow.
    reduced = pruned
    pruned = WrappedFunction(
        reduced.graph,
        variable_holder=VariableHolder(),
        attrs=dict(concrete.function_def.attr),
    )
    pruned._num_positional_args = reduced._num_positional_args  # noqa: SLF001
    pruned._arg_keywords = reduced._arg_keywords  # noqa: SLF001
    if set(pruned.structured_outputs) != required:
        raise RuntimeError("GRACE force-only graph pruning failed")
    if (concrete.function_def.attr.get("_XlaMustCompile") is not None
            and not pruned.function_def.attr["_XlaMustCompile"].b):
        raise RuntimeError("GRACE force-only graph lost XLA compilation")
    return pruned

# Embedded implementation: this runner has no local helper imports.
import csv
import json
import time
from pathlib import Path

import torch
import torch_sim as ts
from ase.io import read


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
METADATA_FILE = REPO / "paper_v2_configs" / "data" / "ref-trajs" / "md_metadata.json"
OUT_ROOT = REPO / "paper_v2_configs" / "data" / "mlip-trajs-torchsim-accelerated"

CHAIN_LENGTH = 1
CHAIN_STEPS = 1
SY_STEPS = 3
SEED = 42
STATE_DTYPE = torch.float32




FAR_AWAY = 52.0  # fake bond vector component, beyond any cutoff


class GraceModel(ModelInterface):
    """TorchSim interface to GRACE compiled inference via DLPack."""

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
            raise ValueError("This compiled runner supports energy and forces only")
        self._compute = prune_grace_stress(self._tp.compute)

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
        df = float((torch.from_numpy(ref.get_forces(apply_constraint=False)).to(out["forces"])
                    - out["forces"]).abs().max())
        if de > energy_atol_per_atom or df > force_atol:
            raise RuntimeError(
                f"bridge disagrees with TPCalculator: |dE|/atom={de:.2e} eV, "
                f"max|dF|={df:.2e} eV/A")
        return de, df


def main():
    # settings
    MODEL_NAME = "grace-oam-force-only-compiled"
    HERE = Path(__file__).resolve().parent
    REPO = HERE.parents[3]
    METADATA_FILE = REPO / "paper_v2_configs" / "data" / "ref-trajs" / "md_metadata.json"
    OUT_ROOT = REPO / "paper_v2_configs" / "data" / "mlip-trajs-torchsim-accelerated"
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

    run_rmse(MODEL_NAME, model, "torch-sim-0.6.1+tf-compiled-dlpack-force-only", validate=None)


if __name__ == "__main__":
    main()
