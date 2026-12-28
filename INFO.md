# Dyna-Mat benchmark protocol

[Quickstart](README.md#try-it-on-cpu) · [Custom models](docs/custom_models.md) · [Reproducing the paper](docs/reproducing_paper.md)

This reference describes the V2 simulation settings and the file format
shared by the MD and analysis scripts. To run the workflow, follow the
[installation guide](docs/installation.md) and [prepare the data](docs/reference_data.md).

## Repository layout

Start a new benchmark with [benchmark.py](benchmark.py). The versioned
directories contain the scripts used for each paper analysis.

| Directory | Purpose |
| --- | --- |
| `paper_v1_configs/` | Original benchmark configurations and scripts used for the first paper version. |
| `paper_v2_configs/` | Revised benchmark with reference-matched MD, eager and accelerated runners, analysis scripts and archived plotting inputs. |
| `custom_model_evaluation/` | Model loaders, reference handling, MD, scoring and comparison reports for [built-in](docs/models.md) and [custom models](docs/custom_models.md). |

These directories are under `paper_v2_configs/`.

| Directory | Contents |
| --- | --- |
| `data/` | [Reference metadata and trajectory setup](docs/reference_data.md), required checkpoint filenames and Matbench scores. |
| `md_eager/` | Baseline, eager NVT MD implementations for ASE and TorchSim. |
| `md_accelerated/` | NVT MD with model-specific inference acceleration for ASE and TorchSim. |
| `e_f_rmses/` | Energy/force evaluation on reference, baseline-MD, and accelerated-MD structures. |
| `pressures/` | Per-frame stress/pressure evaluation and pressure-error aggregation. It also contains pressure-specific copies of the MD runners. |
| `rdfs/` | RDF calculation and comparison with reference trajectories. |
| `vdos/` | Default paper VDOS analysis using mass-weighted Welch velocity spectra, including VDOS-dependent figures and exports. |
| `vdos_legacy/` | Historical VDOS analysis retained for explicit comparisons. |
| `pareto_plots/` | Timing, system-size scaling, and combined accuracy/speed plots. |
| [`manuscript_figures/`](paper_v2_configs/manuscript_figures/README.md) | Revised panel and Pareto layouts, saved inputs and reproducibility checks. |

The [archived model table](paper_v2_configs/manuscript_figures/pareto_per_atom/source/model_metrics.csv)
lists the 17 paper models, tiers and aggregate scores. To see which models
have a built-in loader in the CLI, run `python3 benchmark.py --list-models`.

## V2 MD settings

### Shared physical protocol

V2 runs constant-volume, constant-temperature MD with temperature, timestep,
thermostat, coupling time and duration set by the reference system.
The production loop requests energies and forces. Pressure evaluation
uses stress in a separate pass over the saved configurations.

### Per-system settings

[MD metadata](paper_v2_configs/data/ref-trajs/md_metadata.json) specifies
settings for 19 systems. The paper analyses 14, excluding the five molecular
crystals. The metadata specifies a one-step sampling interval for positions,
energies and forces. The [Zenodo release](https://doi.org/10.5281/zenodo.25730319)
contains 223,013 frames for 13 paper systems. It omits the high-pressure
hydrogen trajectory and all reference energy and force labels. CuAu lacks
reference stress. See [reference selection](docs/reference_data.md#coverage-and-system-selection)
for the CuZrAl trajectory prefix and [Pt/water settings](docs/running_md.md#pt-and-water)
for the masses and constraints.

### Baseline MD

The [eager models](paper_v2_configs/md_eager/) use uncompiled inference.
ORB uses `compile=False`, PET bypasses TorchScript export and NequIP uses
eager mode. The PyTorch runs use strict fp32 with TF32 disabled where
supported. Check the [model constructors](paper_v2_configs/md_eager/model_calculators.json)
and [version registry](paper_v2_configs/md_eager/md_calculator_versions.json)
for model-specific choices.

### Accelerated MD

The [accelerated scripts](paper_v2_configs/md_accelerated/) change inference
while retaining the system-specific physical settings.

| Model family | Acceleration used |
| --- | --- |
| MACE | cuEquivariance fused CUDA kernels plus `torch.compile` in `reduce-overhead` mode. |
| ORB | ORB's compiled inference path (`compile=True`). |
| MatterSim | `torch.compile` applied to the model forward pass. |
| PET | Force-only TorchScript model. |
| NequIP | Force-only AOTInductor artifact with OpenEquivariance. |
| GRACE | Stress-pruned, force-only TensorFlow XLA graph bridged to TorchSim through DLPack. |
| UMA | Separate `compile` and `turbo` scripts. Compile keeps TF32 off. Turbo enables TF32 and `merge_mole`, with a separate predictor for each fixed-composition system. |

The accelerated TorchSim paper cohort uses UMA turbo, the eager TorchSim
versions of eSEN and EquiformerV2, and eager ASE for CHGNet. See the
[source selection code](paper_v2_configs/metric_sources.py) and
[model filters](paper_v2_configs/paper_models.py).

## Running the V2 models

See [installation](docs/installation.md#run-the-paper-models) for hardware,
software and weights. The [MD guide](docs/running_md.md) covers single-model
runs and the full paper cohort. Check [legacy ASE paths](docs/running_md.md#legacy-ase-scripts)
before using the separate ASE launchers. Some scripts look for references
at the repository root or write to a TorchSim directory.

## Evaluating a custom model

Choose an [ASE](docs/custom_models.md#ase) or [TorchSim](docs/custom_models.md#torchsim)
adapter. [benchmark.py](benchmark.py) runs MD, computes the selected metrics
and records per-system and aggregate results. Use `--download-data` to fetch
[public references](docs/reference_data.md) and `--compare` to create a
[comparison report](docs/plotting.md#compare-your-model) in the same run.
The [CPU example](README.md#try-it-on-cpu) tests the interface on generated
silver without reference trajectories.

### Model identifier

The custom ASE runner adds `-ase` to the supplied model name. TorchSim
keeps it unchanged. Include the checkpoint or execution variant in the base
name when comparing implementations. Use the concrete run name in filenames
and timing records. The [model name mapping](paper_v2_configs/model_display_names.py)
normalises runner suffixes for analysis.

### Output format

By default, `benchmark.py` writes trajectories under `results/<name>/trajectories/`.
Quick tests use `results/<name>-quick/trajectories/`. The [lower-level runners](docs/custom_models.md#use-the-lower-level-runners)
use engine-specific directories under `custom_model_evaluation/data/`.
Keep each HDF5 trajectory with the matching timing file.

```text
<output-root>/<system>/
├── nvt_<model>.h5
└── md_timing_<model>.csv
```

Under `data/`, each HDF5 file stores `atomic_numbers`, `masses`, `positions`,
`cell`, `pbc` and `velocities`. Positions and cells use Å. ASE saves
velocities in Å/ps and TorchSim in its internal units of √(eV/u).
`positions`, `cell` and `velocities` have the same number of frames,
including the initial state. For example, the CuZrAl run saves 1,419 frames
for 1,418 MD steps. TorchSim can log scalar properties such as temperature
less often. If the file contains `data/stress`, specify its units in an
attribute (eV/Å³).

The custom runners write the following timing CSV header.

```text
calculator,system,temperature_K,n_steps,time_step_fs,thermostat,tau_fs,record_interval,elapsed_seconds,seconds_per_step,engine,seed
```

The custom runners make an untimed energy and force call before MD and
synchronise the accelerator around the timed interval. Each system's cost
in microseconds per step per atom is `1e6 * seconds_per_step / natoms`,
including fixed atoms. The CLI averages those costs over completed, stable
systems with equal weight. For comparisons, check the device, `engine`,
execution mode and [timing coverage](docs/plotting.md#read-the-accuracy-and-cost-plots).

## Analysis pipeline

After MD, [evaluate and compute metrics](docs/computing_metrics.md) and
[generate plots](docs/plotting.md). The [figure index](paper_v2_configs/manuscript_figures/README.md)
maps the archived plotting inputs to the revised paper.
