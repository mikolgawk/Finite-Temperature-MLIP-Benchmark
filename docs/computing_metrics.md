# Compute benchmark metrics

For a new model, [benchmark.py scores your run](custom_models.md#evaluate-the-trajectories)
automatically. See [how to interpret the scores](#interpret-the-results)
and [compare models](plotting.md#compare-your-model).

The commands below reproduce the paper's separate evaluation and aggregation
steps. Start at the repository root after [importing the original trajectories](reference_data.md#import-original-labelled-trajectories)
and [running MD](running_md.md).

| Metric | Required inputs |
| --- | --- |
| Energy and force RMSE | Predictions on labelled AIMD frames and matching MD completion records |
| Pressure | Reference stress and model stress evaluated on saved MD frames |
| Radial distribution function (RDF) | Reference and model positions and cells over the same duration |
| Vibrational density of states (VDOS) | Matched positions, cells, atomic identities and timesteps |

## Start with RDF and VDOS

These metrics require no further model calls. Preview the commands for the
paper's accelerated TorchSim cohort, then remove `--dry-run` to compute them.

```bash
uv run --script paper_v2_configs/generate_metrics.py \
  --source mlip-trajs-torchsim-accelerated --metric rdf --metric vdos --dry-run
```

| Runner | Eager `--source` | Accelerated `--source` |
| --- | --- | --- |
| ASE | `mlip-trajs-ase` | `mlip-trajs-ase-accelerated` |
| TorchSim | `mlip-trajs-torchsim-eager` | `mlip-trajs-torchsim-accelerated` |

Both [eager ASE directories](running_md.md#check-your-results) use the same
source identifier. Repeat `--metric`, `--source` or `--model` to select multiple
entries. **Filtering models replaces that source's aggregate summaries with
the selected subset.** Preserve earlier summaries if needed and rerun
without the filter before plotting the full cohort.

## Evaluate energy, forces and pressure

These GPU scripts generate the per-model CSVs needed for aggregation.
Run the block that matches your [MD runs](running_md.md#run-a-batch).
The RMSE launchers accept `--dry-run` to preview their scripts.

### TorchSim

For the accelerated paper cohort, include the same three eager substitutions
used in MD. These commands evaluate accelerated TorchSim, eager eSEN and
EquiformerV2, and eager ASE CHGNet.

```bash
export CUDA_VISIBLE_DEVICES=0
bash paper_v2_configs/e_f_rmses/rmse_torchsim_scripts/md-accelerated/run_all_rmses.sh
bash paper_v2_configs/pressures/md_accelerated/torchsim-scripts/run_all_pressures.sh
for model in esen_30M_OAM eq_v2_M_omat; do
  uv run --script "paper_v2_configs/e_f_rmses/rmse_torchsim_scripts/md_eager/rmse_${model}.py"
  uv run --script "paper_v2_configs/pressures/md_eager/torchsim-scripts/pressure_${model}.py"
done
uv run --script paper_v2_configs/e_f_rmses/rmse_ase_scripts/md_eager/rmse_chgnet.py
uv run --script paper_v2_configs/pressures/md_eager/ase-scripts/pressure_chgnet.py
```

For a complete eager TorchSim set, use the eager launchers.

```bash
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/e_f_rmses/rmse_torchsim_scripts/md_eager/run_all_rmses.sh
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/pressures/md_eager/torchsim-scripts/run_all_pressures.sh
```

### ASE

Select the pair of launchers matching your [ASE trajectories](running_md.md#legacy-ase-scripts).
If your eager directory is `mlip-trajs-ase`, append
`--traj-dir paper_v2_configs/data/mlip-trajs-ase` to the eager pressure command.

```bash
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/e_f_rmses/rmse_ase_scripts/md_eager/run_all_rmses.sh
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/pressures/md_eager/ase-scripts/run_all_pressures.sh

CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/e_f_rmses/rmse_ase_scripts/md-accelerated/run_all_rmses.sh
CUDA_VISIBLE_DEVICES=0 bash paper_v2_configs/pressures/md_accelerated/ase-scripts/run_all_pressures.sh
```

### Retry evaluations

RMSE evaluation normally skips completed rows. When recomputing selected
systems, use a separate `--output-dir` and merge the corrected rows afterwards.
Combining `--force`, a restricted `--ref-dir` and the original output directory
discards the other saved rows. See the [TorchSim](../paper_v2_configs/e_f_rmses/rmse_torchsim_scripts/README-torchsim.md)
and [ASE](../paper_v2_configs/e_f_rmses/rmse_ase_scripts/README.md) RMSE guides.

## Compute metrics

Generate all four metric sets for the paper cohort.

```bash
uv run --script paper_v2_configs/generate_metrics.py --source mlip-trajs-torchsim-accelerated
```

Omit `--source` to process all available sources. Add `--metric energy-force`
or `--metric pressure` to rerun one aggregation stage. The
[launcher](../paper_v2_configs/generate_metrics.py) writes tables under
`paper_v2_configs/<metric-directory>/results/<source>/` for `e_f_rmses`,
`pressures`, `rdfs` and `vdos`.

## Interpret the results

Lower errors indicate closer agreement. Check system coverage alongside
each average. A blank score means the metric was unavailable, excluded or
unsuccessful.

- **Energy and force RMSE** measure errors in energy per atom (eV/atom)
  and Cartesian force components (eV/Å) on the reference structures.
  The force calculation includes frozen atoms.
- **RDF error** compares all-pair curves over matching frames. It divides
  the summed absolute differences by the summed absolute deviation of the
  reference RDF from 1, then caps the result at 100%.
- **VDOS error** compares unit-area spectra. [V2](../paper_v2_configs/vdos/README.md)
  reconstructs velocities from positions on both trajectories and uses
  mass-weighted Welch spectra with a 2 ps target window and 50% overlap.
- **Pressure distribution error** and VDOS error measure the fraction of
  non-overlapping area, expressed as a percentage. Pressure MAE (GPa)
  averages the absolute differences between system mean pressures. It
  distinguishes offsets even when the histograms no longer overlap.

A 100% error can be a measured value or a penalty for failed or unstable
MD. [Registered paper failures](../paper_v2_configs/failed_md_runs.md)
contribute 100% to applicable RDF, VDOS and pressure distribution errors.
They contribute no timing, RMSE or pressure MAE. Pressure excludes Pt/water
and CuAu. The default selection excludes five molecular crystals. To include
them, pass `--include-molecular-crystals` to individual evaluators,
aggregation and plotting.

Next, [reproduce the paper plots](plotting.md#reproduce-paper-plots).
