# Manuscript figures

Two sets of manuscript figures use layouts that the topic directories do not produce. Their pipelines live here. Each subdirectory holds its scripts, inputs and output PDFs, and references nothing outside itself.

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

The remaining figures generated from this repository come from the topic directories, such as `e_f_rmses`, `pressures`, `vdos` and `pareto_plots`. Those directories also produce earlier layouts of the figures listed above, which the manuscript no longer uses. In particular, `pareto_plots` measures cost per MD step, whereas the manuscript uses the time per MD step per atom.

## Inputs

The JSON, NPZ and CSV inputs are frozen extracts of the benchmark results behind the manuscript. The code that extracted them is not included, apart from `pareto_per_atom/source/runner_comparison/build_runner_metrics.py`. The pipelines therefore regenerate the figures from these extracts, not from the trajectories. Metric definitions, eligibility rules and failure penalties are those of the topic directories.

## Running

The pipelines need Python 3.12 and Matplotlib 3.11.2, which reproduce the manuscript's font metrics. `observable_panels` also needs PyMuPDF 1.26.5. The commands in each subdirectory's README use `uv` to provide these. Regenerating from the committed inputs reproduces the manuscript PDFs pixel for pixel (compared at 200 dpi).
