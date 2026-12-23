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
