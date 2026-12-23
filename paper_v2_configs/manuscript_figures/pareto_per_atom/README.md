# Pareto fronts with time per MD step per atom (Figs. 7 and S14 to S18)

`source/plot_pareto.py` renders the six Pareto figures into `figs_v2_torchsim/` and writes `pareto_values.csv`. That table lists all 109 plotted points with both timing definitions and both Pareto flags.

| Manuscript figure | File under `figs_v2_torchsim/` | Metric | Pareto-optimal models |
| --- | --- | --- | --- |
| 7 | `pareto_accelerated/figure_7.pdf` | Combined error | 5 |
| S14 | `pareto_accelerated/figure_SI_13.pdf` | Lehmer-mean error | 3 |
| S15 | `rdf_accelerated/figure_SI_14.pdf` | RDF error | 8 |
| S16 | `pressure_accelerated/figure_SI_15.pdf` | Pressure histogram error | 3 |
| S17 | `vdos_accelerated/figure_SI_16.pdf` | VDOS error | 6 |
| S18 | `pareto_accelerated/figure_SI_18.pdf` | Combined error by runner | 5 TorchSim, 3 ASE |

## Regeneration

Run from this directory.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python source/plot_pareto.py
```

## Calculation

The input tables come from the 12 December 2026 benchmark snapshot. The simulation cells contain 96 to 512 atoms. For each eligible run the cost is `1e6 * seconds_per_step / natoms` in microseconds, counting all atoms, including constrained Pt atoms. The horizontal coordinate is the arithmetic mean over systems, with each system weighted equally. The vertical coordinates, including the error penalties, are the observable errors used throughout the manuscript.

The pressure plot omits Pt/water from its timings. The ASE and TorchSim comparison omits Pt/water throughout and matches the successful systems for each shared model. The other plots use all completed, physically stable runs for each model. The same models lie on each frontier whether cost is measured per MD step or per MD step per atom, including the two separate frontiers in the runner comparison. The TorchSim cohort includes the CHGNet ASE fallback.

## Inputs

- `source/timings_and_errors.csv`: per-system timings, atom counts, and RDF and VDOS errors for each model.
- `source/model_metrics.csv`: per-model RDF, VDOS, pressure, combined and Lehmer-mean errors, with mean timings over all systems and over the pressure systems.
- `source/runner_comparison/`: the Fig. S18 inputs and `build_runner_metrics.py`, which rebuilds them from a copy of the benchmark snapshot. See the README there.
