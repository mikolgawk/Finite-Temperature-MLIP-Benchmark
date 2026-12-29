# Dyna-Mat changelog

Software versions identify the benchmark command and its supporting code.
The [`v2-submission` tag](https://github.com/mikolgawk/Finite-Temperature-MLIP-Benchmark/tree/v2-submission)
preserves the revised paper analysis.

## Unreleased

- The [CPU quickstart](README.md#try-it-on-cpu) now uses CHGNet. The standalone
  [ASE check](examples/quickstart.py) requires an explicit `--model-loader`.
- `--download-data` now uses the [Zenodo v2 release](https://doi.org/10.5281/zenodo.25730319)
  by default. It covers 13 of 14 paper systems, including CuAu and Pt/water,
  and omits high-pressure hydrogen and all energy and force labels.
- The [website](https://mikolgawk.github.io/Finite-Temperature-MLIP-Benchmark/#benchmark)
  generates commands for the 13 public systems by default. Users with the
  original hydrogen trajectory can still select all 14.
- `--data-source matbench` keeps the older archive available. The two
  downloads use [separate caches](docs/reference_data.md#verification-and-storage).

## 1.0.0

The first versioned release of [`benchmark.py`](benchmark.py) brings the
V2 simulation and analysis workflow into a single command.

### Benchmark a model

- Run [CHGNet, MACE, MatterSim or Orb](docs/models.md) with isolated
  environments. Load local MACE, CHGNet and MatterSim checkpoints or
  supply a [custom ASE or TorchSim loader](docs/custom_models.md).
- Test integration with `--quick` on generated silver. Use `--check` on
  reference structures to check elements, labels, energy, forces and
  applicable stress and isolated-atom calculations before starting MD.
- Download and verify [public reference data](docs/reference_data.md)
  or import original labelled trajectories.
- Track progress and resume completed stages with `--resume`. New
  `run.json` manifests record the starting software version separately
  from the file format. Older manifests remain readable.

### Evaluate and compare

- Calculate energy and force RMSE, RDF, VDOS, pressure errors and time
  per step per atom. Inspect coverage and failed simulations for each metric.
- [Compare a model with 17 paper models](docs/plotting.md) or compare
  saved runs on common systems. Each HTML report embeds its charts and CSVs.
- [Validate CHGNet on CuZrAl](docs/validation.md) by scoring the same
  trajectories through both analysis paths. The validation report handles
  independent runs that diverge.
- Run [automated checks](.github/workflows/tests.yml) for the CLI, CPU
  integration, V2 analysis and [11 archived figures and 109 Pareto rows](docs/reproducing_paper.md).
- Use repository-relative paths in the archived timing tables and new
  exports for files inside the checkout. The numerical values are unchanged.

### Coverage and limitations

The public archive covers 11 of 14 paper systems and omits energy and force
labels. It supports RDF and VDOS rankings. Pressure ranks need all 12 eligible
systems and combined ranks need the full cohort. The paper's GPU timings
depend on hardware and execution settings. Check the [legacy ASE paths](docs/running_md.md#legacy-ase-scripts)
before running the optional paper scripts.
