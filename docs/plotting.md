# Compare benchmark results

## Compare your model

Add `--compare` when [running a model](custom_models.md#run-full-length-md)
and open `results/my-mlip/comparison/report.html` for a run named `my-mlip`.
To build or refresh that report from a saved run, use its directory
from the repository root.

```bash
uv run --script benchmark.py --compare --output-dir results/my-mlip
```

For saved runs, `--compare` and `--compare-runs` read `run.json` and
`per_system_metrics.csv`. Once the dependencies are installed, you can
rebuild these reports offline without weights, references or trajectories.
Quick tests have no scores and cannot be compared.

## Compare saved runs

Supply at least two distinct run directories. For example, compare the
[ASE and TorchSim examples](custom_models.md#run-full-length-md).

```bash
uv run --script benchmark.py --compare-runs results/my-mlip results/my-mlip-ts
```

Open `results/comparison/report.html`. Run IDs (`R1`, `R2`, …) follow the
input order, even when names coincide. The only optional argument is
`--output-dir` for a separate report directory outside the input runs.
Refreshing the report preserves the previous version in a timestamped
sibling directory and leaves the input runs unchanged.

## Read the report

Each report is a standalone HTML file with embedded plots and downloadable
tables. The same folder contains `model_comparison.csv`,
`per_system_comparison.csv` and available plots in PNG and SVG.

**Check coverage first.** For each of the [17 paper models](../paper_v2_configs/manuscript_figures/pareto_per_atom/source),
the report uses the systems shared by all input runs. It checks system keys,
MD settings and reported counts of atoms, steps and saved frames against
the archive. Conflicting reference hashes also exclude a system.
If one run covers Ag and the other Ag and Au, only Ag contributes to
rankings. Au stays in the system table. With no matches, you still get
the local measurements.

| Metric | What the rank covers |
| --- | --- |
| RDF and VDOS | A run needs a score on every matched system for that metric. Each system has equal weight. The report recalculates the paper models' means on the same subset. |
| Pressure | All 12 eligible systems, excluding Pt/water and CuAu. The archive contains only model-level pressure means. Local pressure errors and MAEs in GPa remain visible for smaller sets. |
| Combined | The mean of the RDF, VDOS and pressure means. A rank needs RDF and VDOS on all 14 systems and pressure on all 12 eligible systems. |
| Energy and force RMSE | Local measurements on labelled data only. Neither metric enters the rankings. |

The [Zenodo release](reference_data.md) supports RDF and VDOS rankings
on 13 systems and local pressure errors on 11. The missing high-pressure
hydrogen trajectory prevents pressure and combined rankings.
A [local summary](custom_models.md#read-the-results) can still report
a combined score on this subset.

**Lower errors are better.** In the [CuZrAl validation](validation.md), the
CLI run scored 2.789% RDF error and ranked 15th of 18. Fourteen paper models
had smaller RDF errors on CuZrAl alone. The denominator includes all eligible
local runs plus the 17 paper models. Ties share a rank. The system table's
RDF and VDOS medians use the paper models alone.

A dash marks a missing value. A missing score leaves that run unranked for
the affected metric. Check `status` before interpreting 100%. Failed or
unstable MD receives a 100% penalty for each applicable observable and
contributes no timing. Successful runs can also reach 100%.

### Read the accuracy and cost plots

In the error chart, compare bars within a column because each metric has
its own scale. In a Pareto plot, lower means less error and further left
means less time per MD step per atom. Only paper models define the frontier.
Moving to a faster model on that frontier increases the error.
Check which systems were timed, the hardware and execution settings
before comparing speeds. The paper used an NVIDIA RTX A6000.

The main plot uses the metric with the most timed local runs, then the
most scored runs. Ties favour combined, RDF, VDOS and pressure in that
order. When comparing several runs, expand the other available plots by
metric. The model CSV records each frontier. Pressure plots exclude
Pt/water from timing and retain CuAu when available.

## Reproduce paper plots

For the submitted panels and Pareto plots from supplied inputs, follow
[Reproducing the paper](reproducing_paper.md). The commands below use the
paper's [metric tables](computing_metrics.md) and timing files. They write
plots under `paper_v2_configs/<metric-directory>/plots/`. Run them from
the repository root. Add `--dry-run` to any `plot_all.py` command to
preview the planned stages.

To plot the accelerated TorchSim cohort, choose the relevant command.

```bash
uv run --script paper_v2_configs/e_f_rmses/plot_all.py --source mlip-trajs-torchsim-accelerated
uv run --script paper_v2_configs/rdfs/plot_all.py --source mlip-trajs-torchsim-accelerated
uv run --script paper_v2_configs/pressures/plot_all.py --dataset torchsim:md_accelerated
uv run --script paper_v2_configs/vdos/plot_all.py --source mlip-trajs-torchsim-accelerated
uv run --script paper_v2_configs/pareto_plots/plot_all.py --source mlip-trajs-torchsim-accelerated
```

Omit the source or dataset option for the pipeline defaults. The
[VDOS guide](../paper_v2_configs/vdos/README.md) explains how to select
ASE explicitly, as VDOS defaults to the available TorchSim sources.
The Pareto pipeline reads `vdos/results/`. For historical results,
pass `--vdos-results-dir paper_v2_configs/vdos_legacy/results`.

### Run individual plots

```bash
# Combined error versus per-atom cost
uv run --script paper_v2_configs/pareto_plots/figure_7.py --source mlip-trajs-torchsim-accelerated

# Runner timings and the ASE versus TorchSim Pareto comparison
uv run --script paper_v2_configs/pareto_plots/figure_SI_17.py
uv run --script paper_v2_configs/pareto_plots/figure_SI_18.py

# VASP convergence from the supplied convergence data
uv run --script paper_v2_configs/dft_settings_plots/plot_vasp_convergence.py --no-update-paper
```

Use the [figure index](../paper_v2_configs/manuscript_figures/README.md)
to match script names to manuscript numbers. For example, the timing
comparison script `figure_SI_17.py` is separate from manuscript Fig. S17,
which shows VDOS error versus cost.

### Interpret costs and exclusions

For each completed, physically stable run the Pareto scripts compute
`1e6 × seconds_per_step / natoms` in microseconds per MD step per atom.
They average these values with equal weight per system. The output tables also
retain whole-cell timings in milliseconds. The [timing helper](../paper_v2_configs/pareto_timing.py)
reads the atom count from the timing CSV, the HDF5 trajectory or the reference
XYZ header. It includes constrained atoms.

- Combined Pareto plots require RDF, pressure and VDOS errors. Accuracy scores
  retain failure penalties. The pressure-only plot excludes Pt/water from timing.
  CuAu contributes a timing despite the missing reference pressure.
- Fig. S18 requires per-system RDF and VDOS scores and pressure metrics from
  both accelerated sources. Both runners exclude Pt/water. Shared configurations
  use identical successful systems for timing. Other models use their own
  eligible systems. The comparison excludes ASE UMA-S-P1 and UMA-M-P1 turbo.
- Correlations with force RMSE and external scores use successful, stable
  simulations. Keep the corresponding trajectories and timing records as well
  as the [Matbench score tables](../paper_v2_configs/data/matbench-scores/).
  A new model can contribute only to comparisons for which it has scores.
