# Dyna-Mat

Benchmark machine-learned interatomic potentials against *ab initio* molecular
dynamics (MD). Compare radial distribution functions (RDFs), pressure and
vibrational density of states (VDOS) with reference trajectories, and
measure the time per MD step per atom.

**[Interactive benchmark](https://mikolgawk.github.io/Finite-Temperature-MLIP-Benchmark/)** · [Zenodo dataset](https://doi.org/10.5281/zenodo.25730319) · [Preprint](https://arxiv.org/abs/2607.03433) · [Benchmark protocol](INFO.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)

## Try it on CPU

From the repository root on Linux or WSL, use Python 3.10+ and
[uv](docs/installation.md#first-run) to test CHGNet.

```bash
python3 benchmark.py --model chgnet --auto-env --quick
```

The first run prepares a [cached environment](docs/installation.md#automatic-environments)
with CHGNet and its bundled weights. It runs 10 MD steps on 32 generated
silver atoms and saves the trajectory and timing in `results/chgnet-quick/`.
This check needs no reference data and produces no accuracy scores.

## Benchmark your model

[Generate benchmark commands](https://mikolgawk.github.io/Finite-Temperature-MLIP-Benchmark/#benchmark) for the 13 public systems, all 14 paper systems or a single system.

| What you have | Where to start |
| --- | --- |
| Pretrained CHGNet, MACE, MatterSim or Orb | [Built-in models](docs/models.md) or `python3 benchmark.py --list-models` |
| A MACE, CHGNet or MatterSim checkpoint | [Load your weights](docs/models.md#use-your-own-weights), e.g. `--model mace --checkpoint trained.model` |
| Another potential | Write a small [ASE](docs/custom_models.md#ase) or [TorchSim](docs/custom_models.md#torchsim) loader |

Download the [242 MB reference archive](docs/reference_data.md) from Zenodo
and check CHGNet on the first CuZrAl frame.

```bash
python3 benchmark.py --model chgnet --auto-env --system bulkCuZrAl --download-data --check
```

After the [first-frame check](docs/custom_models.md#check-compatibility-before-md),
replace `--check` with `--compare` to run all 1,418 steps and score the model.
Open `results/chgnet/comparison/report.html` for [RDF and VDOS rankings](docs/plotting.md#read-the-report)
against the 17 paper models on CuZrAl. You can also [compare saved runs](docs/plotting.md#compare-saved-runs).

To check **all 13 public systems** in a fresh checkout, omit `--system bulkCuZrAl`
and keep `--download-data`. The full 14-system benchmark also needs the original
high-pressure hydrogen trajectory. Energy and force RMSE require
[labelled trajectories](docs/reference_data.md#import-original-labelled-trajectories).

## Reproduce the paper

Rebuild 11 figures and verify all 109 Pareto points from the included data.

```bash
uv run --script paper_v2_configs/manuscript_figures/verify_figures.py
```

See [Reproducing the paper](docs/reproducing_paper.md) for the figure index,
the `v2-submission` snapshot and instructions for recomputing the metrics.

## Citation and licence

Cite the preprint using [CITATION.cff](CITATION.cff). Report the software
version from `python3 benchmark.py --version` or the commit you used.
The [MIT licence](LICENSE) covers the project's own code and software
documentation. The [Dyna-Mat v2 reference trajectories](https://doi.org/10.5281/zenodo.25730319)
are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Other data, figures, weights, pseudopotentials and third-party software
retain their respective terms.
