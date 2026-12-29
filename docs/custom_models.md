# Test your own model

For CHGNet, MACE, MatterSim or Orb, start with the [built-in model guide](models.md).
For a custom loader, [install the dependencies](installation.md#bring-your-own-model)
in your model environment. Run the commands below from the repository
root using that environment's `python`.

## Test the interface

Choose **one** loader. Each example checks integration on 32 generated Ag
atoms for ten MD steps, with no reference download or accuracy scores.
If your model cannot handle Ag, skip to [checking a supported system](#check-compatibility-before-md).

### ASE

In `my_model.py`, define `make_calculator()` to load your weights and return
an ASE `Calculator`. Its `implemented_properties` must include `energy` and
`forces`. Supply a scalar total energy in eV and an `(N, 3)` force array in
eV/Å. To receive the device requested on the command line, declare
`make_calculator(*, device="cpu")`.

```bash
python benchmark.py --model my_model.py --name my-mlip --quick --device cpu
```

### TorchSim

Try the [Lennard-Jones loader](../examples/torchsim_lj.py). Its parameters
are illustrative. Adapt a copy named `my_torchsim.py` for your own potential.

```bash
python benchmark.py --model examples/torchsim_lj.py --name lj --backend torchsim --quick --device cpu
```

Define `make_model(device, dtype, compute_stress=False)`. The loader receives
a `torch.device` and `torch.dtype`. Return a callable with matching `.device`
and `.dtype` attributes. Given a TorchSim state, it should return a dictionary
of tensors with `energy` of shape `(1,)` in eV and `forces` of shape `(N, 3)`
in eV/Å. For pressure, also supply `stress` of shape `(1, 3, 3)` in eV/Å³.

## Check compatibility before MD

Run `python benchmark.py --list-systems` to choose a system within your model's element coverage.
Choose the command for your backend and keep the same systems and metrics for
the full run. The first [public reference download](reference_data.md) is
242 MB even for one system. Later runs reuse verified files. In a fresh
checkout, omit `--system` and its values to check all 13 Zenodo systems.

```bash
python benchmark.py --model my_model.py --system bulkAg --download-data --check
```

```bash
python benchmark.py --model my_torchsim.py --backend torchsim --device cpu \
  --system bulkAg bulkAu --metrics rdf vdos --download-data --check
```

Look for `OK` in the `Result` column for each system. `E/F ms` times one
energy and force call after warm-up. With default metrics, `Labels` shows
`skipped` on public data because it lacks energy and force labels. With
`--metrics rdf vdos`, both `Labels` and `Stress` show a dash. For labelled
hydrogen and molecular crystals, the static check also tests the isolated-atom
predictions needed for RMSE. These calls are outside the reported timing.
A pass cannot establish MD stability or accuracy.

The check writes no benchmark results. To try up to ten steps on the
downloaded systems, replace `--download-data --check` with `--name trial --quick`
and omit `--metrics`. Use `--quick` separately from `--download-data`,
`--check` and `--compare`.

## Run full-length MD

Keep `--download-data` and replace `--check` with `--name NAME --compare`.
The ASE example runs 24,881 steps on silver at 600 K. The TorchSim example
also runs 20,162 steps on gold and scores RDF and VDOS for both systems.

```bash
python benchmark.py --model my_model.py --name my-mlip \
  --system bulkAg --download-data --compare
```

```bash
python benchmark.py --model my_torchsim.py --name my-mlip-ts --backend torchsim --device cpu \
  --system bulkAg bulkAu --metrics rdf vdos --download-data --compare
```

Open `results/<name>/comparison/report.html` for the [matched comparison](plotting.md#compare-your-model).
If you ran both examples, [compare their saved results](plotting.md#compare-saved-runs).
Only silver contributes to the rankings because it is common to both runs.
Gold stays visible in the system table.

```bash
python benchmark.py --compare-runs results/my-mlip results/my-mlip-ts
```

## Benchmark options

Use `python benchmark.py --help` for all options. The runner passes only
explicitly declared arguments to a loader. A zero-argument factory works
if it configures the requested device and precision itself.

| Option | Behaviour |
| --- | --- |
| `--model` | Python file or importable module. Append `:function_name` to select a different factory. [Built-in models](models.md) also accept `--auto-env`. |
| `--backend` | `ase` (default) or `torchsim`. |
| `--name` | Required for custom loaders except with `--check`. Use a distinct name or output directory for each checkpoint, input selection or execution mode. |
| `--system` | Exact metadata keys or unique names before the first underscore. Repeat or pass several together. With no selection, the CLI expects all 14 paper systems unless you add `--download-data`. |
| `--include-molecular-crystals` | Include five optional crystals from [Matbench Discovery](reference_data.md#other-data-sources) or local originals. To choose individual crystals, pass their keys to `--system`. |
| `--metrics` | Choose `energy-force`, `rdf`, `vdos`, `pressure`, `timing` or `all` (default). `energy-force` alone skips MD. All MD runs record timings. |
| `--device` | ASE follows the loader default. TorchSim uses CUDA when available, otherwise CPU. |
| `--dtype` | TorchSim accepts `float32` (default) or `float64`. Set ASE precision in the loader. |
| `--accelerated` | Provide `make_accelerated_calculator()` or `make_accelerated_model()`, or declare `accelerated` in the main factory. The loader must enable the optimisation itself. |
| `--download-data` | Fetch and verify selected systems. With no selection, use available originals and fill gaps from the 13-system Zenodo archive. Omit the model and name to download only. |
| `--data-source` | With `--download-data`, select `zenodo` (default), `matbench`, a verified local HDF5 file or an [original folder or ZIP](reference_data.md#import-original-labelled-trajectories) locally or online. |
| `--ref-root` | Directory for [cached references](reference_data.md#verification-and-storage) and original `<system>/traj.extxyz` files. Retains the checked-in metadata unless you also supply `--metadata`. |
| `--output-dir` | New runs default to `results/<name>/` or `results/<name>-quick/`. Use `--output-dir DIR --compare` alone to refresh a saved report. |
| `--resume` | [Retry unfinished stages](#resume-a-run) of the same run. |

## Monitor progress

The CLI reports progress and elapsed time on standard error. Terminal bars
track MD steps and prediction frames. For fresh multi-system runs it
estimates total time remaining from completed systems and remaining
trajectory lengths. This estimate depends on system size and model cost.
On resume, only active stages show estimates. Redirected logs receive
occasional plain-text updates. Use `--no-progress` to silence updates and
minimise their timing overhead.

## Evaluate the trajectories

The default command runs MD with an untimed energy and force call first.
Both engines apply the [Pt/water settings](running_md.md#pt-and-water).
The command then evaluates the selected metrics automatically.

- **Energy and forces** use single-point predictions on labelled AIMD frames.
  Public trajectories omit these labels. Explicit RMSE requests require originals.
  Hydrogen requires an isolated-atom prediction with the same checkpoint.
  Molecular crystals also require the isolated C and H files in the
  naphthalene reference directory.
- **RDF and VDOS** use matched trajectory lengths and the
  [V2 metric definitions](computing_metrics.md#interpret-the-results).
- **Pressure** uses potential stress on saved model frames and excludes
  Pt/water and CuAu. For a separate stress calculation, declare
  `compute_stress=False` in the main loader or provide `make_pressure_calculator()`
  or `make_pressure_model()` using the same weights. Otherwise the CLI tries
  the original model. Disable stress work during MD for comparable timings.
  Unsupported pressure is reported and skipped by default. Requesting
  `--metrics pressure` explicitly makes unavailable model stress an error.

## Read the results

Use the [comparison guide](plotting.md#read-the-report) to interpret ranks.
For local results, see `summary.csv` for means and coverage counts,
then inspect `per_system_metrics.csv` and `failed_runs.csv`. The
`trajectories/` directory contains [MD outputs](../INFO.md#output-format)
and `metrics/` contains per-frame predictions and curves for each system.

- Timing is the equal-weight mean of each successful system's microseconds
  per step divided by its total atom count, including fixed atoms.
- Integration failures and unstable runs receive 100% for requested,
  applicable RDF, VDOS and pressure errors. They contribute no timing,
  RMSE or pressure MAE. Input and analysis errors leave missing scores blank.
  Check `status` to distinguish penalties from genuine 100% errors.
- For new runs, the automatic stability check flags non-finite states, moving
  pinned atoms or temperatures above ten times the target in at least half
  the saved frames including the last. This is a heuristic. The paper used a
  [manual audit](../paper_v2_configs/failed_md_runs.md).
- The combined error averages the three observable means only when every
  eligible system in your run has a score for each metric. The [paper comparison](plotting.md#compare-your-model)
  requires complete benchmark coverage for a combined rank.

## Resume a run

`run.json` records the loader source digest, selected metadata, reference
paths, file sizes, modification times and run settings, including the
resolved device when available. New runs store the starting Dyna-Mat
release in `software_version`. The `version` field describes the file format.
Resuming a run preserves its original manifest. `progress/` tracks completed stages.
Repeat the command with `--resume` to reuse them. A changed or missing
trajectory triggers fresh MD and dependent scores. Superseded curves
move to `superseded/`. An interrupted MD simulation restarts at step zero.

For presets, the CLI also checks the model package version and the contents
of any file supplied with `--checkpoint`. Keep other dependencies, cached weights
and files read inside custom Python loaders unchanged. Use a fresh directory
if they change.

For both `--check` and benchmark runs, exit codes are 0 on success
(including optional skips), 1 for system failures and 2 for setup or
reporting errors. Fix the reported problem before retrying.

## Use the lower-level runners

The [standalone ASE check](../examples/quickstart.py) calls `make_calculator()`
without arguments. The calculator must provide energy and forces without
advertising stress. Run it in your model environment. Each run creates a
fresh directory under `output/quickstart/`.

```bash
python examples/quickstart.py --model-loader my_model.py
```

For MD-only integration with the [paper analysis scripts](computing_metrics.md),
the original entry points remain available. These expect a zero-argument,
energy-and-force-only loader. Set `--output-root` as shown below and use
`--system` to restrict the default collection of 19 systems.

| Entry point under `custom_model_evaluation/` | Output root |
| --- | --- |
| `md_eager/ase-scripts/md_custom_model.py` | `paper_v2_configs/data/mlip-trajs-ase-eager` |
| `md_eager/torchsim-scripts/md_custom_model.py` | `paper_v2_configs/data/mlip-trajs-torchsim-eager` |
| `md_accelerated/ase-scripts/md_custom_model.py` | `paper_v2_configs/data/mlip-trajs-ase-accelerated` |
| `md_accelerated/torchsim-scripts/md_custom_model.py` | `paper_v2_configs/data/mlip-trajs-torchsim-accelerated` |
