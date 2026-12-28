# Manuscript figures

Run this command from the repository root to regenerate the figures below with Python 3.12, Matplotlib 3.11.2 and PyMuPDF 1.26.5. The inline dependencies are managed by uv.

```bash
uv run --script paper_v2_configs/manuscript_figures/verify_figures.py
```

The command renders the supplied inputs in a temporary directory. It compares the output with the checked-in figures at 200 dpi and verifies the 109 rows in `pareto_values.csv`. Use `--output-dir output/reproduced` to keep the outputs in a new directory.

| Manuscript figure | Pipeline | File under `<pipeline>/figs_v2_torchsim/` |
| --- | --- | --- |
| Fig. 3 | `observable_panels` | `rdf_accelerated/fig_3.pdf` |
| Fig. 4 | `observable_panels` | `pressure_accelerated/figure_4.pdf` |
| Fig. 5 | `observable_panels` | `vdos_accelerated/figure_5.pdf` |
| Fig. S4 | `observable_panels` | `rdf_accelerated/figure_SI_4.pdf` |
| Fig. S7 | `observable_panels` | `pressure_accelerated/figure_SI_6.pdf` |
| Fig. 7 | `pareto_per_atom` | `pareto_accelerated/figure_7.pdf` |
| Fig. S14 | `pareto_per_atom` | `pareto_accelerated/figure_SI_13.pdf` |
| Fig. S15 | `pareto_per_atom` | `rdf_accelerated/figure_SI_14.pdf` |
| Fig. S16 | `pareto_per_atom` | `pressure_accelerated/figure_SI_15.pdf` |
| Fig. S17 | `pareto_per_atom` | `vdos_accelerated/figure_SI_16.pdf` |
| Fig. S18 | `pareto_per_atom` | `pareto_accelerated/figure_SI_18.pdf` |

The topic directories generate the other benchmark analysis figures and can plot new runs. Their Pareto scripts also use time per MD step per atom. The scripts here preserve the manuscript layout and annotation positions for the submission cohort.

## Inputs and reproduction

The supplied JSON, NPZ and CSV files are extracts of the benchmark results. The panel assembly also uses the original vector overview charts for pressure and VDOS. The full MD trajectories are separate. The following guides explain the two ways to reproduce the figures.

- [Observable panels](observable_panels/README.md) and [per-atom Pareto plots](pareto_per_atom/README.md) render individual figures from the supplied inputs.
- [Panel extraction](observable_panels/README.md#rebuilding-the-inputs-from-benchmark-results), [Pareto extraction](pareto_per_atom/README.md#rebuilding-the-inputs-from-benchmark-results) and [runner comparison](pareto_per_atom/source/runner_comparison/README.md) rebuild the plotting data after [generating the benchmark metrics](../../docs/computing_metrics.md#compute-metrics).

The tests use the saved data and small fixtures. They cover the model and system selections, failure penalties, correlations with Matbench scores, and Pareto membership. Run these from the repository root.

```bash
uv run --no-project --python 3.12 --with pytest --with pandas --with matplotlib --with seaborn --with scipy python -m pytest -q paper_v2_configs/manuscript_figures
```
