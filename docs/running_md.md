# Run molecular dynamics with the paper models

To test a new model, use [benchmark.py](custom_models.md). This page covers
the original V2 scripts for reproducing the paper's MD runs. Run the commands
from the repository root after [setting up the GPU and model weights](installation.md#run-the-paper-models)
and [importing the original trajectories](reference_data.md#import-original-labelled-trajectories).
The scripts look for `traj.extxyz` and skip missing inputs. The public
`public.extxyz` conversions work with `benchmark.py` only.

## Choose one runner

Choose ASE or TorchSim and eager or accelerated inference. See the
[protocol](../INFO.md#v2-md-settings) for the inference settings and the
[metadata](../paper_v2_configs/data/ref-trajs/md_metadata.json) for each
system's temperature, thermostat, timestep and duration.

Preview the available accelerated TorchSim scripts without launching a GPU job.

```bash
bash paper_v2_configs/md_accelerated/torchsim-scripts/run_all_md.sh --dry-run
```

To run one model, select its script. This example runs accelerated MACE-MP-0
on GPU 0 for each available reference system.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --script paper_v2_configs/md_accelerated/torchsim-scripts/md_mace_mp_0.py
```

## Run a batch

To rebuild the paper's accelerated TorchSim cohort, run the accelerated
scripts plus three eager models. The [paper selection](../paper_v2_configs/paper_models.py)
uses the UMA turbo variants. The accelerated launcher also runs UMA compile
variants, which the paper analysis filters out.

```bash
export CUDA_VISIBLE_DEVICES=0
bash paper_v2_configs/md_accelerated/torchsim-scripts/run_all_md.sh
uv run --script paper_v2_configs/md_eager/torchsim-scripts/md_esen_30M_OAM.py
uv run --script paper_v2_configs/md_eager/torchsim-scripts/md_eq_v2_M_omat.py
uv run --script paper_v2_configs/md_eager/ase-scripts/md_chgnet.py
```

For the full eager TorchSim set, run
`bash paper_v2_configs/md_eager/torchsim-scripts/run_all_md.sh`.
Each `run_all_md.sh` runs models sequentially, continues after individual
failures and saves logs under `logs/md/` next to the launcher. Append
`--dry-run` to preview the scripts.

### Legacy ASE scripts

Before using the separate ASE batches, check the input and output paths in
the chosen scripts. Most legacy ASE runners resolve `data/ref-trajs/` from
the repository root. The V2 references live under `paper_v2_configs/data/ref-trajs/`.
Several eager ASE scripts also set `OUT_ROOT` to `mlip-trajs-torchsim-eager`.
Keep ASE outputs in a dedicated ASE directory for analysis. The
[CHGNet runner](../paper_v2_configs/md_eager/md_chgnet_force_only.py)
above already uses the V2 input path and `mlip-trajs-ase-eager`.

```bash
bash paper_v2_configs/md_eager/ase-scripts/run_all_md.sh --dry-run
bash paper_v2_configs/md_accelerated/ase-scripts/run_all_md.sh --dry-run
```

## Check your results

The [analysis scripts](../paper_v2_configs/metric_sources.py) expect these
directories under `paper_v2_configs/data/`.

| Runner | Eager | Accelerated |
| --- | --- | --- |
| TorchSim | `mlip-trajs-torchsim-eager` | `mlip-trajs-torchsim-accelerated` |
| ASE | `mlip-trajs-ase-eager` or `mlip-trajs-ase` | `mlip-trajs-ase-accelerated` |

Keep eager ASE runs together. If both directories exist, discovery prefers
`mlip-trajs-ase-eager`. For each system, look for `nvt_<model>.h5` and a
matching `md_timing_<model>.csv` with a positive step count. An empty timing
file can mark a failed run and cause the script to skip it on retry. Check
the log and preserve partial outputs separately before rerunning.
[Completion checks](../paper_v2_configs/md_success.py) also exclude
[registered physical failures](../paper_v2_configs/failed_md_runs.md).

## Pt and water

For the Pt(111) slab with 24 water molecules, the benchmark fixes the
bottom 12 Pt atoms. The [reference settings](../paper_v2_configs/pt_water.py)
assign masses of 2.0, 16.0 and 195.08 u to H, O and Pt. The thermostat
uses 288 mobile degrees of freedom. Verify these settings when using
legacy ASE scripts. Timing counts all 108 atoms.

Next, [evaluate energies, forces and pressure and compute metrics](computing_metrics.md).
