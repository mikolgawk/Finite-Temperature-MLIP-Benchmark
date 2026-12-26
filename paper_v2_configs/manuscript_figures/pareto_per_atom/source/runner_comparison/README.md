# ASE and TorchSim comparison

Use `mean_time_per_step_per_atom_us` in `figure_SI_18_metrics.csv` for the horizontal axis in microseconds per atom per MD step. Each of the 24 rows retains the same combined observable error as the manuscript. For comparison, the old horizontal coordinate is `mean_time_per_step_ms`. The columns `was_pareto` and `is_pareto` report Pareto membership using the old and new cost definitions, respectively.

`figure_SI_18_timings.csv` contains the 299 individual system timings underlying the plot. Each system contributes its recorded seconds per MD step multiplied by one million and divided by its number of atoms. The model value is the arithmetic mean of these per-system values. For the seven configurations shared by the two runners, each configuration uses the intersection of successful runs in both implementations. Other configurations retain their own successful runs. Each mean spans 12 or 13 systems.

The inputs are from the 12 December 2026 benchmark snapshot. As in the manuscript, both runners exclude the Pt/water system from the accuracy and timing means for this comparison. The pressure error already excludes Pt/water and CuAu. The RDF mean is rounded to three decimals as in the benchmark pipeline. The RDF and VDOS means retain failure penalties.

## Checks

- Reconstructing the full archive before excluding Pt/water reproduces all 24 archived timing means, RDF means and VDOS means within 1e-8 in their respective units.
- All 24 points for the unnormalised cost after excluding Pt/water match the vector points in the manuscript's `pareto_accelerated/figure_SI_18.pdf` within 0.000023 ms and 0.000002 percentage points.
- All seven shared model pairs use identical system lists across runners.
- Pareto membership is unchanged for each runner separately, with five TorchSim and three ASE points on their respective frontiers.

The CSVs can be regenerated with `python3 build_runner_metrics.py --root /path/to/archived/paper_v2_configs`, adding `--ssh HOST` when the archive is on a remote host. Plotting from the supplied metrics table does not require the archive.

## Regenerate the comparison tables

From the repository root, first generate the accelerated TorchSim and ASE benchmark inputs. Then run the standard S18 exporter and stage the two plotting tables in a new directory.

```sh
uv run --script paper_v2_configs/pareto_plots/figure_SI_18.py --data-only
STAGE=$(mktemp -d)
python3 paper_v2_configs/manuscript_figures/pareto_per_atom/source/runner_comparison/build_runner_metrics.py --root paper_v2_configs --output-dir "$STAGE"
```

The second command supports both the original snapshot, where the upstream summary included Pt/water, and the current per-atom summary, where it is already excluded. The exporter verifies the timing and error means for the corresponding system selection and checks matched system lists across runners. The current version also verifies the per-atom cost against the upstream summary. If you omit `--output-dir`, the script replaces the two tables beside it.
