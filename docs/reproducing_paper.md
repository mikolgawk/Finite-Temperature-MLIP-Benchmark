# Reproduce the Dyna-Mat paper

The [preprint](https://arxiv.org/abs/2607.03433) describes an earlier cohort.
The [v2-submission snapshot](https://github.com/mikolgawk/Finite-Temperature-MLIP-Benchmark/tree/v2-submission)
records the revised analysis of 17 models on 14 systems. Report the tag or
commit used for your calculation when [citing the work](../CITATION.cff).

| Goal | Inputs needed |
| --- | --- |
| [Check 11 figures and the Pareto table](#verify-the-archived-figures-on-cpu) | Included plotting inputs and a CPU |
| [Validate the CLI on CuZrAl](#validate-a-model-run) | CHGNet and one system from the public reference archive |
| [Recompute all metrics](#rebuild-the-analysis-from-trajectories) | Original labelled trajectories, model weights and the paper's MD outputs or new simulations |

## Verify the archived figures on CPU

From the repository root, run the following command with [uv](installation.md).
It uses the supplied plotting inputs, including the original pressure and
VDOS overview panels. You need no GPU, checkpoints or trajectory download.

```bash
uv run --script paper_v2_configs/manuscript_figures/verify_figures.py
```

The [verification script](../paper_v2_configs/manuscript_figures/verify_figures.py)
rebuilds 11 PDFs in a temporary directory and compares their rendered pixels
at 200 dpi with the checked-in PDFs. It also compares all 109 rows in the
[Pareto table](../paper_v2_configs/manuscript_figures/pareto_per_atom/pareto_values.csv).
A successful run ends with `Verified 11 PDFs at 200 dpi and all 109 Pareto rows.`
The [Paper regression job](../.github/workflows/tests.yml) runs this check
and the V2 test suite on every push and pull request.

To keep the outputs, supply a new directory.

```bash
uv run --script paper_v2_configs/manuscript_figures/verify_figures.py --output-dir output/reproduced
```

| Manuscript figures | What is reproduced |
| --- | --- |
| 3–5, S4, S7 | [RDF, pressure and VDOS panels](../paper_v2_configs/manuscript_figures/observable_panels/README.md) |
| 7, S14–S17 | [Error versus time per MD step per atom](../paper_v2_configs/manuscript_figures/pareto_per_atom/README.md) |
| S18 | [ASE and TorchSim Pareto fronts](../paper_v2_configs/manuscript_figures/pareto_per_atom/source/runner_comparison/README.md) |

## Validate a model run

Use the [CHGNet validation](validation.md) to compare the benchmark CLI
and the V2 runner on CuZrAl. It checks the initial state, a short MD run
with identical forces and the RDF and VDOS scores on both full trajectories.

## Rebuild the analysis from trajectories

The [Zenodo release](https://doi.org/10.5281/zenodo.25730319) covers 13 of 14
paper systems. It omits the pre-existing high-pressure hydrogen trajectory
and all energy and force labels. Full reproduction requires the original
labelled trajectories. With those inputs, follow the paper workflow.

1. [Set up the environment](installation.md) and [prepare the labelled reference trajectories](reference_data.md#import-original-labelled-trajectories).
2. [Run the paper models](running_md.md), including the eager substitutions for the accelerated cohort.
3. [Evaluate and aggregate the metrics](computing_metrics.md) for the required sources.
4. [Generate analysis plots](plotting.md#reproduce-paper-plots). To rebuild the inputs for the 11 archived figures,
   follow the [extraction instructions](../paper_v2_configs/manuscript_figures/README.md#inputs-and-reproduction).

The [manuscript tests](../paper_v2_configs/manuscript_figures/README.md#inputs-and-reproduction)
check the extraction logic using archived values and small fixtures. You
can run these tests without the original trajectories.
