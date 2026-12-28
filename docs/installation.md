# Installation

Use Bash on Linux or WSL. Run the commands in the directory containing
[benchmark.py](../benchmark.py). The `v2-submission` tag preserves the
paper scripts and predates this command.

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
make sure it is on your `PATH`. If you already ran the README example,
continue to [built-in models](#automatic-environments) or [custom loaders](#bring-your-own-model).

```bash
uv --version
uv run --script benchmark.py --model emt --quick
```

The [CPU example](../examples/ase_emt.py) uses ASE's built-in EMT calculator
on generated silver. The first run can download Python and dependencies.
It needs no model weights, GPU or AIMD files. Look under `results/emt-quick/`
for the trajectory and timing record. For a fresh run, add a new name
such as `--name emt-second`. Benchmark scores require [reference data](reference_data.md).

The smaller [ASE-only check](../examples/quickstart.py) is available
with `uv run --script examples/quickstart.py`. It creates a fresh folder
under `output/quickstart/` each time.

## Automatic environments

For a [built-in calculator](models.md#try-chgnet-on-cpu), start with Python
3.10 or later and `uv` on your `PATH`. With `--auto-env`, uv creates a
Python 3.12 environment for the selected packages. Your active environment
stays unchanged. The first run may download Python, packages and weights.
Subsequent runs reuse the installation for the same model family, PyTorch
backend and package requirements. Repeat the command after an interrupted
install.

Include `--auto-env` each time, including with `--resume`. The benchmark
records the Python and package versions in `run.json` and checks them
before resuming. See the [built-in model guide](models.md) for pretrained
models, local checkpoints and manual installation.

- The default is CPU. For a compatible NVIDIA GPU, `--device cuda:0`
  selects the PyTorch 2.8.0 CUDA 12.8 build (`cu128`). The automatic GPU
  setup has not been tested.
- Environments are stored under `$XDG_CACHE_HOME/dyna-mat/envs`, which
  defaults to `~/.cache/dyna-mat/envs`. Set `DYNAMAT_ENV_DIR` to choose
  a different environment directory.

## Bring your own model

For custom ASE and TorchSim loaders, omit `--auto-env`. Create a new
environment and install the shared dependencies declared in
[benchmark.py](../benchmark.py). If you already have a compatible
environment, activate it and run just the install command.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r benchmark.py
```

You can now run the [ASE example](custom_models.md#ase). For the
[TorchSim example](custom_models.md#torchsim) on CPU, also install the
following packages.

```bash
uv pip install --torch-backend cpu "torch==2.8.0" "torch-sim-atomistic==0.6.1"
```

For GPU runs, use a PyTorch build compatible with your hardware in place of
the CPU build. Install your potential in the same environment. Use its
`python` to run [the benchmark](custom_models.md). The isolated environment
created by `uv run --script benchmark.py` cannot see your custom packages.

## Run the paper models

The [MD scripts](running_md.md) use separate environments for different
models. Use `uv run --script` for scripts with inline dependency declarations.
Check the chosen script for its CUDA requirements, device and checkpoint
path. The paper's GPU runs require a compatible NVIDIA GPU and driver.

For example, the eager EquiformerV2 and eSEN runners look for
`eqV2_86M_omat_mp_salex.pt` and `esen_30m_oam.pt` in
`paper_v2_configs/data/models/`. Obtain any required weights from the
model provider. The repository includes a [list of these filenames](../paper_v2_configs/data/models/models).

Once the [reference trajectories](reference_data.md) and model inputs are
in place, [run MD](running_md.md) and [compute metrics](computing_metrics.md).
