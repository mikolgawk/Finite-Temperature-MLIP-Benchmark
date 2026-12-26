# Detailed benchmark information

[Back to the concise README](README.md).

Benchmarking suite for evaluating machine-learned interatomic potentials
(MLIPs) under finite-temperature molecular dynamics (MD). The benchmark
compares MLIP trajectories with ab initio MD (AIMD) references using:

- energy and force errors;
- radial distribution functions (RDFs);
- pressure errors;
- vibrational density of states (VDOS); and
- MD throughput and accuracy/speed Pareto plots.

## Table of contents

- [Repository layout](#repository-layout)
- [V2 MD settings](#v2-md-settings)
  - [Shared physical protocol](#shared-physical-protocol)
  - [Per-system settings](#per-system-settings)
  - [Baseline MD](#baseline-md)
  - [Accelerated MD](#accelerated-md)
- [Running V2 TorchSim MD](#running-v2-torchsim-md)
  - [Requirements](#requirements)
- [Evaluating a custom model](#evaluating-a-custom-model)
  - [Intended layout](#intended-layout)
  - [Model identifier](#model-identifier)
  - [ASE adapter](#ase-adapter)
  - [TorchSim adapter](#torchsim-adapter)
  - [Accelerated adapters](#accelerated-adapters)
  - [Output format](#output-format)
  - [Running the V2-equivalent pipeline](#running-the-v2-equivalent-pipeline)
- [Analysis pipeline](#analysis-pipeline)

## Repository layout

The configurations are organized by paper version:

| Directory | Purpose |
| --- | --- |
| `paper_v1_configs/` | Original benchmark configurations and scripts used for the first paper version. |
| `paper_v2_configs/` | Revised benchmark with reference-matched MD, eager and accelerated runners, expanded analysis pipelines, refreshed checkpoints, and an audited precision policy. |
| `custom_model_evaluation/` | Test your own model to the V2 ASE and TorchSim interfaces and evaluate it with the same physical and analysis pipeline. |

The main V2 directories are:

| Directory | Contents |
| --- | --- |
| `data/` | Reference metadata, can be accessed here [ref_trajs](https://liveuclac-my.sharepoint.com/:f:/g/personal/ucapgaw_ucl_ac_uk/IgDVLaV3scIoRrNqO_GcZgpFAZFw4slacdg6_dNUyIWn1fw?e=ifA7Id) |
| `md_eager/` | Baseline, eager NVT MD implementations for ASE and TorchSim. |
| `md_accelerated/` | NVT MD with model-specific inference acceleration for ASE and TorchSim. |
| `e_f_rmses/` | Energy/force evaluation on reference, baseline-MD, and accelerated-MD structures. |
| `pressures/` | Per-frame stress/pressure evaluation and pressure-error aggregation. It also contains pressure-specific copies of the MD runners. |
| `rdfs/` | RDF calculation and comparison with reference trajectories. |
| `vdos/` | Default paper VDOS analysis using mass-weighted Welch velocity spectra, including VDOS-dependent figures and exports. |
| `vdos_legacy/` | Historical VDOS analysis retained for explicit comparisons. |
| `pareto_plots/` | Timing, system-size scaling, and combined accuracy/speed plots. |
| [`manuscript_figures/`](paper_v2_configs/manuscript_figures/README.md) | Revised panel and Pareto layouts, saved inputs and reproducibility checks. |

The V2 calculator catalog contains 17 models: CHGNet, EquiformerV2,
eSEN-30M-OAM, GRACE-2L-MPtrj, GRACE-2L-OAM-L, MACE-MH-1-OMAT, MACE-MP-0, MACE-MPA-0,
MatterSim-v1.0.0-5M, NequIP-OAM-L, orb-v2, orb-v3-conservative, orb-v3-direct, PET-OAM-XL,
PET-OMAT-XL, UMA-S-P1, and UMA-M-P1. Dedicated runner coverage differs
slightly between workflows; the available `md_*.py` files are the source of
truth for a particular runner directory.

<!-- ## What changed in V2

The principal changes from V1 are:

- V2 has separate eager (`md_eager/`) and inference-accelerated
  (`md_accelerated/`) workflows, each with native ASE and TorchSim variants.
- The physical MD workload is matched to each reference trajectory through
  [`md_metadata.json`](paper_v2_configs/data/ref-trajs/md_metadata.json), rather
  than using one fixed production length for every system.
- The model panel grew from 15 to 17 entries. ORB v3 direct and PET OMat XL were
  added, and MatterSim moved from the 1M to the 5M checkpoint.
- PyTorch workloads use an audited strict-fp32 policy where supported:
  `torch.set_float32_matmul_precision("highest")`, TF32 disabled, and cuDNN
  autotuning disabled. GRACE MP remains fp64 because its distributed SavedModel
  cannot be recast without unavailable source metadata. UMA turbo is an explicit
  performance variant that enables TF32.
- Production calculations request energy and forces only; stress/virial branches
  are disabled. Stress is evaluated separately by the pressure pipeline.
- V2 adds TorchSim/ASE RMSE runners, a complete pressure pipeline, VDOS analysis,
  and timing/Pareto plotting.

For reproducibility, model constructors, checkpoints, versions, and precision
notes are recorded in:

```text
paper_v2_configs/md_eager/model_calculators.json
paper_v2_configs/md_eager/md_calculator_versions.json
paper_v2_configs/md_accelerated/model_calculators.json
paper_v2_configs/e_f_rmses/model_calculators.json
paper_v2_configs/pressures/model_calculators.json -->

## V2 MD settings

### Shared physical protocol

Both `paper_v2_configs/md_eager/` and `paper_v2_configs/md_accelerated/` run the same
physical workload. **Accelerated** settings refer to faster model inference.

### Per-system settings

<!-- These values are taken directly from the current V2 metadata:

| System | T (K) | dt (fs) | Thermostat | tau (fs) | Length (ps) |
| --- | ---: | ---: | --- | ---: | ---: |
| Anthracene | 293 | 0.5 | Nose-Hoover | 20 | 8.0000 |
| Ag | 600 | 1.0 | Nose-Hoover | 40 | 24.8810 |
| Au | 1500 | 1.0 | Nose-Hoover | 40 | 20.1620 |
| Cu | 1000 | 1.0 | Nose-Hoover | 40 | 36.0070 |
| CuAu | 500 | 1.0 | Nose-Hoover | 40 | 1.1050 |
| CuZrAl | 1500 | 1.0 | Nose-Hoover | 40 | 1.4180 |
| LiMgAlZnSn | 600 | 1.0 | Nose-Hoover | 40 | 3.0150 |
| LiMgAlZnSn | 900 | 1.0 | Nose-Hoover | 40 | 2.1810 |
| MoS2 | 300 | 1.0 | velocity rescaling | 1 | 20.0000 |
| Pt3Co | 300 | 1.0 | Nose-Hoover | 40 | 20.9270 |
| CsSnI3 | 500 | 1.0 | Nose-Hoover | 40 | 14.7580 |
| H | 1050 | 0.2 | velocity rescaling | 10 | 0.3568 |
| MAPbBr3 | 300 | 0.5 | Nose-Hoover | 20 | 30.0000 |
| Naphthalene | 295 | 0.5 | Nose-Hoover | 20 | 3.7785 |
| Pentacene | 295 | 0.5 | Nose-Hoover | 20 | 7.7895 |
| Picene | 295 | 0.5 | Nose-Hoover | 20 | 7.0755 |
| Pt(111) + 24 H2O | 380 | 1.0 | Nose-Hoover | 40 | 3.8430 |
| Tetracene | 295 | 0.5 | Nose-Hoover | 20 | 8.0000 |
| TiSe2 | 400 | 1.0 | Nose-Hoover | 40 | 14.7160 | -->

Per-system MD metadata is located in `paper_v2_configs/data/ref-trajs/md_metadata.json`

For CuZrAl, all energy, force, RDF, pressure and VDOS metrics use original
frames 0 through 1417 inclusive. If preparing the reference from the
2,718-frame release, copy the first 1,418 complete extxyz records into the
benchmark's `traj.extxyz`. Its SHA-256 digest is
`1102c35f4388307e0267d50c00894d82544197a4c4a8384fd3f728f6a8415aac`.
The 1 fs sampling interval gives 1.417 ps between the first and last positions.

All systems currently use a position, energy, and force print stride of one.
Stress also has stride one where it exists in the reference calculation; the
CuAu reference contains no stress.

### Baseline MD

`paper_v2_configs/md_eager/` provides the comparison workload without optional
inference acceleration:

- PyTorch models run eagerly; ORB explicitly uses `compile=False`, PET bypasses
  its default TorchScript export, and NequIP uses eager mode.
- Strict fp32 and disabled TF32 are used wherever supported.
- TorchSim output is written under
  `paper_v2_configs/data/mlip-trajs-torchsim-eager/`.
- ASE uses the same directory with `-ase` in run names, allowing engine-matched
  trajectories and timings to coexist.

The baseline TorchSim directory contains 15 model scripts. CHGNet is available
through ASE only, and GRACE MP does not have a baseline dedicated runner.

### Accelerated MD

`paper_v2_configs/md_accelerated/` keeps the physical settings fixed and changes
only the model execution path:

| Model family | Acceleration used |
| --- | --- |
| MACE | cuEquivariance fused CUDA kernels plus `torch.compile` in `reduce-overhead` mode. |
| ORB | ORB's compiled inference path (`compile=True`). |
| MatterSim | `torch.compile` applied to the model forward pass. |
| PET | Force-only TorchScript model. |
| NequIP | Force-only AOTInductor artifact with OpenEquivariance. |
| GRACE | Stress-pruned, force-only TensorFlow XLA graph bridged to TorchSim through DLPack. |
| UMA | Separate `compile` and `turbo` scripts. Compile keeps TF32 off; turbo enables TF32 and `merge_mole`, with a separate predictor for each fixed-composition system. |

Accelerated TorchSim output is written under
`paper_v2_configs/data/mlip-trajs-torchsim-accelerated/`; accelerated ASE output
uses `paper_v2_configs/data/mlip-trajs-ase-accelerated/`.

The accelerated directories contain runners for GRACE, MACE, MatterSim,
NequIP, ORB, PET, and UMA. CHGNet, EquiformerV2, and eSEN currently have no
dedicated accelerated runner.

## Running V2 TorchSim MD

### Requirements

- Linux or WSL;
- `uv` on `PATH`;
- a CUDA-capable NVIDIA GPU compatible with the dependencies declared in each
  script's inline `uv` metadata;
- reference trajectories under
  `paper_v2_configs/data/ref-trajs/<system>/traj.extxyz`; and
- any required local checkpoints under `paper_v2_configs/data/models/`.

Install `uv` on Linux or WSL with Astral's standalone installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

If `curl` is unavailable, use `wget`:

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

Restart the shell after installation so the updated `PATH` is loaded, then
verify the installation:

```bash
uv --version
```

Alternative installation methods and version-pinned installers are documented
in the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Each model script declares its own Python dependencies and can be run directly
with `uv`. From the repository root:

```bash
# Run every baseline TorchSim model sequentially.
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/md_eager/torchsim-scripts/run_all_md.sh

# Run every accelerated TorchSim variant sequentially.
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/md_accelerated/torchsim-scripts/run_all_md.sh
```

Use `--dry-run` to list the commands without launching MD:

```bash
bash paper_v2_configs/md_eager/torchsim-scripts/run_all_md.sh --dry-run
bash paper_v2_configs/md_accelerated/torchsim-scripts/run_all_md.sh --dry-run
```

Run one model with:

```bash
uv run --script paper_v2_configs/md_eager/torchsim-scripts/md_orb_v3.py
uv run --script paper_v2_configs/md_accelerated/torchsim-scripts/md_orb_v3.py
```

<!-- Batch logs are saved below the selected script directory at
`logs/md/<timestamp>_<pid>/`. The launchers continue after a model process
fails and return a non-zero status if any model failed.

TorchSim scripts skip a model/system pair when its timing CSV already exists.
This includes a zero-byte CSV, which is used as a failure marker. Remove the
empty timing CSV and any partial HDF5 trajectory before retrying a failed pair.
Missing initial structures are reported and skipped. -->

## Running V2 ASE MD

To run ASE MD simply use

```bash
# Run every baseline TorchSim model sequentially.
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/md_eager/ase-scripts/run_all_md.sh

# Run every accelerated TorchSim variant sequentially.
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/md_accelerated/ase-scripts/run_all_md.sh
```

## Evaluating a custom model

`custom_model_evaluation/` is intended to let a model developer run the same
benchmark protocol as `paper_v2_configs/` without adding their model to the
paper's fixed 17-model catalog. The developer supplies one native ASE runner
and one TorchSim runner. The model-independent analysis stages then consume
their trajectories and timings.

Four production-MD entry points backed by two shared runners are provided. Each
loads a model-construction function from a Python module, runs every system in the V2
metadata, and writes trajectories and timings in the schema consumed by the
analysis pipeline:

- [`md_custom_model.py`](custom_model_evaluation/md_eager/ase-scripts/md_custom_model.py)
  for a baseline ASE `Calculator`;
- [`md_custom_model.py`](custom_model_evaluation/md_eager/torchsim-scripts/md_custom_model.py)
  for a baseline TorchSim-compatible model;
- [`md_custom_model.py`](custom_model_evaluation/md_accelerated/ase-scripts/md_custom_model.py)
  for an accelerated ASE `Calculator`; and
- [`md_custom_model.py`](custom_model_evaluation/md_accelerated/torchsim-scripts/md_custom_model.py)
  for an accelerated TorchSim-compatible model.

The scripts use `paper_v2_configs/data/ref-trajs/` by default, so copying the
reference data is optional. Outputs are kept under `custom_model_evaluation/data/`.
To make the V2 RDF launcher discover a run directly, set `--output-root` to
`paper_v2_configs/data/mlip-trajs-ase` or
`paper_v2_configs/data/mlip-trajs-torchsim-eager`, respectively.

### Intended layout

```text
custom_model_evaluation/
├── data/
│   ├── ref-trajs/                   AIMD inputs and md_metadata.json
│   ├── models/                      local custom checkpoints
│   ├── mlip-trajs-ase/              baseline ASE results
│   ├── mlip-trajs-torchsim-eager/   baseline TorchSim results
│   ├── mlip-trajs-ase-accelerated/  accelerated ASE results, if available
│   └── mlip-trajs-torchsim-accelerated/
├── md_eager/
│   ├── _ase_runner.py               shared ASE implementation
│   ├── _torchsim_runner.py          shared TorchSim implementation
│   ├── ase-scripts/md_custom_model.py
│   └── torchsim-scripts/md_custom_model.py
├── md_accelerated/
│   ├── ase-scripts/md_custom_model.py
│   └── torchsim-scripts/md_custom_model.py
├── e_f_rmses/                       custom ASE/TorchSim RMSE adapters
├── pressures/                       stress-enabled custom calculator
├── rdfs/                            V2 RDF pipeline or a configured wrapper
├── vdos/                    refined V2 VDOS pipeline or a configured wrapper
└── pareto_plots/                    combined custom-model report
```

By default, the runners use the reference trajectories and metadata directly
from `paper_v2_configs/data/ref-trajs/`. They can instead be copied or linked
under `custom_model_evaluation/data/ref-trajs/` and selected with `--metadata`
and `--ref-root`. Do not change temperatures, timesteps, thermostat settings,
trajectory lengths, or print strides: using the same metadata is what makes the
custom result directly comparable with V2.

### Model identifier

Choose one stable base identifier such as `my-model`. The TorchSim runner uses
that identifier unchanged; the ASE runner appends `-ase`, producing
`my-model-ase`. The concrete run identifier is used consistently in the HDF5
and timing filenames, file metadata, and the timing CSV's `calculator` field.
Pass that concrete identifier to downstream `--model` filters.

Preserve other deliberate execution suffixes in the base name. For example,
eager and accelerated implementations may use `my-model-eager` and
`my-model-compile`. These names prevent results from overwriting each other and
ensure that downstream discovery treats them as separate executions.

### ASE adapter

The ASE script must construct an `ase.calculators.calculator.Calculator`
compatible object. For production MD it must provide:

- total energy in eV through `atoms.get_potential_energy()`;
- forces in eV/Angstrom through `atoms.get_forces()`;
- support for the elements and periodic cells in all selected systems; and
- stress disabled so the timed MD workload remains energy/force only.

Put the model-specific setup in a small Python module with a zero-argument
zero-argument function. The runner loads either a file path or an importable module:

```python
# my_ase_model.py
def make_calculator():
    from my_package import MyCalculator

    return MyCalculator(checkpoint="checkpoint.pt", device="cuda")
```

Run a one-step adapter check, then remove `--max-steps` for the complete
reference-matched workload:

```bash
python custom_model_evaluation/md_eager/ase-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_ase_model.py:make_calculator \
  --system bulkAg_600K_Kapil \
  --max-steps 1 \
  --output-root /tmp/my-model-ase-smoke

python custom_model_evaluation/md_eager/ase-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_ase_model.py:make_calculator
```

Install ASE, NumPy, and h5py alongside the dependencies required by the custom
calculator. The calculator-loading function is called outside the timing boundary.

A second, stress-enabled calculator is required by the pressure stage. Its ASE
stress must use the ASE sign convention and eV/Angstrom^3 units. Pressure is
deliberately evaluated separately so stress computation is not included in the
production MD timing.

### TorchSim adapter

The TorchSim script must wrap the model in a TorchSim-compatible model object
that accepts a TorchSim simulation state and returns total energy and forces.
It must use the same checkpoint, dtype policy, cutoff, and physical model as the
ASE adapter. It must expose the `device` and `dtype` attributes required by
`torch_sim.integrate`. Production stress must be disabled.

The TorchSim runner uses the same model-loading convention:

```python
# my_torchsim_model.py
def make_model():
    from my_package import load_torchsim_model

    return load_torchsim_model("checkpoint.pt", compute_stress=False)
```

```bash
python custom_model_evaluation/md_eager/torchsim-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_torchsim_model.py:make_model \
  --system bulkAg_600K_Kapil \
  --max-steps 1 \
  --output-root /tmp/my-model-torchsim-smoke

python custom_model_evaluation/md_eager/torchsim-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_torchsim_model.py:make_model
```

Install TorchSim, PyTorch, ASE, and h5py alongside the custom model's own
dependencies. Use `--device` and `--dtype` to match the model. The loading
function is called once, and the first energy/force evaluation for every system
is kept outside the reported MD timing.

### Accelerated adapters

The accelerated entry points use exactly the same metadata, thermostats,
integration settings, seed, trajectory schema, and timing boundary as the
baseline entry points. Their different defaults are:

| Interface | Output root | Engine label |
| --- | --- | --- |
| ASE | `data/mlip-trajs-ase-accelerated/` | `ase+custom-accelerated` |
| TorchSim | `data/mlip-trajs-torchsim-accelerated/` | `torch-sim+custom-accelerated` |

The entry points do not guess how to optimize an arbitrary model. The supplied
model-loading function must return the accelerated implementation, with
compilation or artifact loading performed before it returns. For example:

```python
# my_accelerated_torchsim_model.py
import torch
from my_package import load_my_torchsim_model


def make_model():
    model = load_my_torchsim_model()
    model.forward = torch.compile(model.forward, mode="reduce-overhead")
    return model
```

Run a smoke test and then the full accelerated workloads with:

```bash
python custom_model_evaluation/md_accelerated/ase-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_accelerated_ase_model.py:make_calculator \
  --system bulkAg_600K_Kapil \
  --max-steps 1 \
  --output-root /tmp/my-model-ase-accelerated-smoke

python custom_model_evaluation/md_accelerated/ase-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_accelerated_ase_model.py:make_calculator

python custom_model_evaluation/md_accelerated/torchsim-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_accelerated_torchsim_model.py:make_model \
  --system bulkAg_600K_Kapil \
  --max-steps 1 \
  --output-root /tmp/my-model-torchsim-accelerated-smoke

python custom_model_evaluation/md_accelerated/torchsim-scripts/md_custom_model.py \
  --model-name my-model \
  --model-loader ./my_accelerated_torchsim_model.py:make_model
```

If no native TorchSim adapter exists, the custom wrapper is responsible for:

- converting atomic numbers, positions, cells, periodicity, and batches from
  the TorchSim state into the model's input representation;
- preserving gradients when forces are obtained from energy derivatives;
- returning outputs in TorchSim's expected units and shapes; and
- rebuilding neighbour information when required by the model.

The ASE and TorchSim runners should be tested first on one system and a few
steps. Compare their initial energy and forces before launching the full set;
matching trajectories alone is not a sufficient adapter validation.

### Output format

Downstream V2 analysis discovers results by directory and filename, so custom
runners must preserve the V2 schema:

```text
data/<trajectory-source>/<system>/
├── nvt_<model>.h5
└── md_timing_<model>.csv
```

The HDF5 trajectory must contain, under `data/`, atomic numbers, masses,
positions, cell vectors, periodic-boundary flags, and velocities. Positions and
cells use Angstrom; velocities use Angstrom/ps. A stress-enabled trajectory
additionally stores `data/stress` in eV/Angstrom^3 and identifies the stress
units in an attribute. Frame counts must agree across all time-dependent
datasets.

The timing CSV uses the V2 columns:

```text
calculator,system,temperature_K,n_steps,time_step_fs,thermostat,tau_fs,
record_interval,elapsed_seconds,seconds_per_step,engine,seed
```

Follow the timing boundary of the V2 runner used as the template and synchronize
the accelerator before and after it. Model loading and explicit artifact export
belong outside the reported interval. Compilation may occur eagerly during
setup or lazily on the first model call, so record whether compilation/warmup is
inside or outside the timing boundary. Include enough detail in `engine` to
distinguish ASE/TorchSim and eager/accelerated execution.

### Running the V2-equivalent pipeline

Each stage has a different custom-model integration point:

| Stage | Custom-model requirement |
| --- | --- |
| MD and timing | Run the baseline ASE and TorchSim entry points over every entry in `md_metadata.json`; optionally repeat with both accelerated entry points, retaining the same physical settings. |
| Energy/force RMSE | Add matching ASE and TorchSim RMSE wrappers that load exactly the same model/checkpoint as MD and call the shared `run_rmse(...)` implementation on the AIMD reference frames. |
| Pressure | Supply a stress-enabled ASE calculator or a stress-enabled HDF5 trajectory, then run `pressure_pipeline.py` with the custom trajectory root. |
| RDF | Place HDF5 trajectories in one of the four standard trajectory-source directories. The RDF pipeline discovers `nvt_<model>.h5` automatically and accepts `--model <model>`. |
| VDOS | Supply positions, cells and matching timestep/stride settings, then point `vdos/run_vdos_pipeline.py --data-dir` at the custom trajectory root. Reference and MLIP velocities are reconstructed consistently from unwrapped positions. |
| Pareto report | Combine the custom timing CSVs with its RMSE, RDF, VDOS, and pressure metric rows, then pass those files to the Pareto plotting script. Unknown models are displayed in the `Other` tier. |

A typical implementation sequence is:

1. Use the default V2 reference metadata, or copy it and its referenced AIMD
   trajectories under `custom_model_evaluation/data/ref-trajs/`.
2. Implement the ASE and TorchSim model modules, then run the generic scripts
   with `--system` and `--max-steps` for a short validation. Compare their
   initial energy/force output.
3. Run the complete reference-matched NVT workload with both engines. Confirm
   that every requested system has a non-empty HDF5 trajectory and timing CSV.
4. Add ASE and TorchSim RMSE wrappers using the same loader functions, then
   evaluate the AIMD frames and aggregate energy/force errors.
5. Add a stress-enabled ASE calculator for pressure evaluation. Do not reuse a
   production calculator whose stress branch was intentionally removed.
6. Run RDF and VDOS comparison on the produced trajectories.
7. Merge all metric rows with MD timings and generate the final Pareto report.

Useful V2 entry points to reuse or wrap are:

```text
paper_v2_configs/e_f_rmses/rmse_ase_scripts/ase_rmse.py
paper_v2_configs/e_f_rmses/rmse_torchsim_scripts/torchsim_rmse.py
paper_v2_configs/pressures/pressure_pipeline.py
paper_v2_configs/rdfs/run_rdf_pipeline.py
paper_v2_configs/vdos/run_vdos_pipeline.py
paper_v2_configs/pareto_plots/figure_7.py
```

Custom analysis paths and defaults:

- the V2 RDF scripts still assume their own `paper_v2_configs/data/` location;
  use the runner's `--output-root` option or link the custom results into one of
  the standard source directories; and
- the refined VDOS stage accepts `--data-dir` and `--metadata` for custom
  trajectories; use separate `--results-dir` and `--plots-dir` paths to keep
  custom results apart from the benchmark; and
- the combined Pareto script defaults to the eager TorchSim outputs generated by
  this workflow; pass `--source mlip-trajs-torchsim-accelerated` to plot the
  accelerated outputs instead.

The four entry points automate the full baseline and accelerated
reference-matched production-MD workloads for a custom model. The
model-independent analysis stages remain separate commands because pressure
needs a stress-enabled model and the final plots combine outputs from several
stages.

## Analysis pipeline

V2 metric calculations, raw RMSE and pressure evaluations, and timing/Pareto
analysis exclude anthracene, naphthalene, pentacene, picene, and tetracene by
default. This also applies when running the individual analysis scripts.
Use `--include-molecular-crystals` to opt in, for example:

```bash
uv run --script paper_v2_configs/generate_metrics.py --include-molecular-crystals
uv run --script paper_v2_configs/rdfs/run_rdf_pipeline.py --include-molecular-crystals
```

Explicit `--exclude-system-type` arguments still apply when opting in.
Regenerate the relevant metrics and plots to refresh previously saved reports.

The V2 analysis stages consume reference, baseline, or accelerated trajectories:

```text
e_f_rmses/   Evaluate per-frame energy and force errors, including isolated-atom
             energy corrections and aggregation by system type.
pressures/   Evaluate stress and hydrostatic pressure separately from the
             force-only production loop, then aggregate pressure errors.
rdfs/        Compare MLIP and reference RDFs over matched simulated time.
vdos/ Reconstruct velocities from unwrapped positions and compare
              mass-weighted Hann-windowed Welch spectra over matched time.
pareto_plots/ Combine accuracy/similarity metrics with MD timings and scaling.
```

The standard metric and Pareto entry points use `vdos/results/` by
default. Welch spectra use a 2 ps target window, 50% overlap, at least four
segments and fourfold zero padding. The original `vdos_legacy/` scripts and results
remain available for historical comparisons; pass `--vdos-results-dir
paper_v2_configs/vdos_legacy/results` to the standard Pareto plotting pipeline to use
those scores explicitly. There is no automatic fallback to the old metrics.

Plot the refined results with:

```bash
uv run --script paper_v2_configs/vdos/plot_all.py
uv run --script paper_v2_configs/pareto_plots/plot_all.py
```

Native ASE sources are supported by the ordinary refined VDOS plots. The
TorchSim-only dependent plotting stages are skipped for those sources; use
`vdos/figure_SI_18.py` to compare the two accelerated runners with
separate Pareto frontiers. Its two refined VDOS summaries must already exist.
The standard Pareto plots report microseconds per MD step per atom. They read
`natoms` or `n_atoms` from the timing CSV, then try the HDF5 atom count or
the first line of the reference XYZ trajectory. Include all atoms in the cell,
including constrained Pt atoms. A valid timing without an atom count raises
an error. The calculation averages per-system costs with equal weights.
The pressure-only timing excludes Pt/water. CuAu contributes a timing even
though it lacks reference pressure.

SI18 excludes Pt/water from both the accuracy scores and the timing data.
It reads per-system RDF and VDOS scores alongside the source summaries.
For each shared configuration, SI18 averages timings over identical successful
systems in both runners. Observable errors retain failure penalties.
Configurations shown for only one runner keep their own eligible systems.
SI18 excludes ASE UMA-S-P1 and UMA-M-P1 turbo configurations; the corresponding
TorchSim results and all underlying benchmark metrics are retained.

Pressure evaluation, aggregation, and plots always exclude Pt(111) + 24 H2O,
including previously saved results. CuAu cannot contribute a
reference pressure because its AIMD trajectory has no stress values.

<!-- ## V1 historical MD

The original `paper_v1_configs/md_production/` ASE workflow ran 80,000 steps at
0.25 fs (20 ps), saved every tenth frame, and used a thermostat damping time of
`100 * timestep`. The five molecular crystals were run separately through the
i-PI harness documented in
[`paper_v1_configs/md_production/molecular_crystals_ipi/generic/README.md`](paper_v1_configs/md_production/molecular_crystals_ipi/generic/README.md).

`paper_v1_configs/md_timings/` contains the original short timing workload. It
runs 0.2 ps over a reduced system set with a 25 fs damping time and includes
startup costs in the measured interval. -->
