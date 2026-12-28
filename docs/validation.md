# Check the benchmark CLI against the V2 workflow

This optional check runs CHGNet on 150 atoms of CuZrAl at 1,500 K using
the [benchmark CLI](custom_models.md) and the [original V2 runner](../paper_v2_configs/md_eager/md_chgnet_force_only.py).
Each runs MD independently. The check then scores **each saved trajectory
twice**. A pass means both scoring paths agree on the same files. Separate
MD runs can diverge even with the same seed.

## CPU result for CuZrAl

| Source | RDF error | VDOS error |
| --- | ---: | ---: |
| Benchmark CLI | 2.789111% | 3.676144% |
| V2 runner on CPU | 2.789111% | 3.676144% |
| Archived V2 result | 2.785117% | 3.675869% |

The separate CPU runs produced identical saved positions and velocities
at all 1,419 frames. On both trajectories the two analyses and the
independent calculation from the curves agreed to full reported precision.
The CPU errors exceeded the archived values by 0.003994 percentage points
for RDF and 0.000274 for VDOS, calculated before rounding.

In a separate check, the two model loads had identical weights and gave
identical predictions for frames 709 and 1417. At frame 0 they differed
by 0.0167 meV/atom in energy and 4.55e-5 eV/Å in RMS force component.
Repeated inference with a single loader also showed this variation.
Exact agreement of these two MD runs does not guarantee bitwise
reproducibility across machines or model loads.

## Run the check

From the repository root, use Bash and [uv](installation.md) to create
a separate environment. The original V2 script writes trajectories with
TorchSim even though ASE integrates the equations of motion. These commands
install CPU-only PyTorch and CHGNet 0.4.2, which provides checkpoint 0.3.0.

```bash
uv venv --python 3.12 output/venv-validation
source output/venv-validation/bin/activate
uv pip install --torch-backend cpu 'torch==2.8.0' 'torch-sim-atomistic==0.6.1' \
  'chgnet==0.4.2' tqdm -r benchmark.py
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m custom_model_evaluation.validation --device cpu
```

To reproduce the CPU result above, this check explicitly selects the original
[Matbench Discovery reference](reference_data.md) with five-decimal coordinates.
The main benchmark now defaults to [Zenodo](https://doi.org/10.5281/zenodo.25730319)
with eight-decimal coordinates. Allow for a 204 MB Matbench download on first
use and two full 1,418-step MD runs. The CPU check changes only the
device selection in an isolated copy of the V2 script. For a GPU run, use
a CUDA-enabled PyTorch environment and `--device cuda:0`. The GPU path uses
the V2 script unchanged.

Open `results/validation-chgnet-cuzral/analysis/report.md`. The same directory
contains `diagnostics.png`, `diagnostics.pdf`, `frames.csv`, the V2 analysis
outputs and `validation.json` with hashes, package versions and full-precision
errors. The separate [paper comparison](plotting.md#read-the-report) for
the CLI run is in `results/validation-chgnet-cuzral/cli/comparison/report.html`.

### Recheck a saved validation

Keep the original inputs and results in place. Use the same device option
and a new report directory. The following command recomputes the scores
without repeating MD.

```bash
python -m custom_model_evaluation.validation --device cpu --analyze-only \
  --report-dir results/validation-chgnet-cuzral/recheck
```

For a new pair of simulations, omit `--analyze-only` and use a fresh
`--output-dir`. For a recheck of a non-default run, repeat its `--output-dir`.

## What the check establishes

- Both paths use the V2 ASE calculator factory, CHGNet checkpoint 0.3.0,
  the same initial structure and Maxwell–Boltzmann seed 42, a 1 fs step
  and a Nosé–Hoover thermostat with 40 fs coupling. The initial velocities
  are independently reconstructed from the seed.
- A 10-step control supplies the V2 forces at their exact coordinates to the
  CLI integrator. All 11 configurations and the six saved state arrays must
  agree exactly. Two fresh model loads are also compared on reference frames
  0, 709 and 1417, with energy and force differences reported separately.
- Each run saves 1,419 frames including step zero. The scores use frames
  0–1417 to match the contiguous reference prefix. The benchmark and V2
  scripts must produce byte-identical reference and model curve CSVs for
  both RDF and VDOS on each trajectory.
- Both scoring paths share the V2 numerical routines. An additional check
  sums the absolute RDF differences relative to the reference deviation
  from unity and takes half the integral of the absolute difference of the
  unit-area VDOS curves. The absolute tolerance is 1e-10 percentage points
  for each error on **the same input files**.

The [archive](../paper_v2_configs/manuscript_figures/pareto_per_atom/source/timings_and_errors.csv)
provides CuZrAl scores without the original CHGNet trajectory. One pair of
runs cannot establish a statistical tolerance. The public reference omits
DFT energy and force labels. This validation covers RDF and VDOS, leaving
pressure, static RMSE and GPU performance outside its scope.
