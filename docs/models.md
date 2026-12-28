# Run a model without writing Python

Use a built-in calculator for [pretrained weights](#try-chgnet-on-cpu)
or [your own checkpoint](#use-your-own-weights). All presets use eager ASE
on CPU by default. For other architectures, TorchSim or acceleration,
use a [custom loader](custom_models.md).

## Try CHGNet on CPU

From the repository root on Linux or WSL, use Python 3.10 or later and
[uv on your PATH](installation.md#first-run).

```bash
python3 benchmark.py --list-models
python3 benchmark.py --model chgnet --auto-env --quick
```

The list shows packages installed in the current interpreter. A dash is
normal when using `--auto-env`. The second command prepares a
[cached environment](installation.md#automatic-environments) with CHGNet
and its bundled weights. It runs ten MD steps on 32 generated silver atoms and
saves the trajectory and timing in `results/chgnet-quick/`.

Keep `--auto-env` on each run, including when you add `--resume`. To use
an existing environment, [run with its Python](#manual-installation) and
omit `--auto-env`.

| Pretrained `--model` choices | Packages for manual installation |
| --- | --- |
| `chgnet` (0.3.0) | `chgnet==0.4.2` |
| `mace-mp-0` (medium), `mace-mpa-0` (medium), `mace-mh-omat` (MH-1 with `omat_pbe`) | `mace-torch==0.3.16` |
| `mattersim-v1-1m`, `mattersim-v1-5m` | `mattersim==1.2.5 torchvision==0.23.0 torchaudio==2.8.0` |
| `orb-v2`, `orb-v3-omat` (conservative inf), `orb-v3-direct-omat` (direct 20) | `orb-models==0.6.2` |

MACE, MatterSim and Orb may download the selected weights on first use.
The provider's terms apply to each model. For the ASE-only demonstration,
use `--model emt` in the [quickstart](../README.md#try-it-on-cpu).

## Use your own weights

Choose the command for your model and replace the path with a trusted
local file. Checkpoint loaders can execute code. If your model does not
support silver, go straight to the [reference check](#test-your-weights-on-reference-structures).

```bash
python3 benchmark.py --model mace --checkpoint path/to/trained.model --auto-env --quick
python3 benchmark.py --model chgnet --checkpoint path/to/trainer.pth.tar --auto-env --quick
python3 benchmark.py --model mattersim --checkpoint path/to/trained.pth --auto-env --quick
```

For multihead MACE, add `--head NAME` with the exact training head to
each command. CHGNet expects a trainer checkpoint that `CHGNet.from_file`
can read. The CLI uses the same weights for MD and stress evaluation.

## Test your weights on reference structures

Check a model on the first CuZrAl frame before committing to full MD.
The first [Zenodo reference download](reference_data.md) is 242 MB.

```bash
python3 benchmark.py --model mace --checkpoint path/to/trained.model --auto-env \
  --system bulkCuZrAl --download-data --check
```

Replace `bulkCuZrAl` with a supported key from `python3 benchmark.py --list-systems`
or omit `--system bulkCuZrAl` to check all available systems (13 in a fresh
checkout). Add `--metrics rdf vdos` to skip stress.
The [compatibility check](custom_models.md#check-compatibility-before-md)
reports missing inputs and prediction timings without running MD or
writing benchmark results.

After the [README check](../README.md#benchmark-your-model) or the MACE
check above, try ten steps with CHGNet on the downloaded CuZrAl structure.
Use a fresh name to keep this run separate from the generated silver example.
Run `--quick` separately from `--download-data`.

```bash
python3 benchmark.py --model chgnet --auto-env --name chgnet-cuzral --system bulkCuZrAl --quick
```

## Score a full trajectory

Run CuZrAl at 1,500 K for 1,418 steps, then open the [comparison report](plotting.md#compare-your-model)
under `results/<name>/comparison/report.html`. Choose CHGNet (`chgnet`)
or your own MACE checkpoint (`my-mace`).

```bash
python3 benchmark.py --model chgnet --auto-env --system bulkCuZrAl --download-data --compare
```

```bash
python3 benchmark.py --model mace --checkpoint path/to/trained.model --auto-env \
  --name my-mace --system bulkCuZrAl --download-data --compare
```

The public data supports RDF, VDOS and pressure where available. This
single-system report ranks RDF and VDOS against the paper models. Pressure
rankings require all 12 eligible systems. Static energy and force RMSE
require labelled references. Stress is evaluated separately from MD.
Compare timings only on matching hardware and execution settings.
Several archived runs used accelerated TorchSim.

`--name` defaults to the model key, or the key plus `-custom` for local
weights. Quick tests add `-quick` to the directory name. Choose a new name
when changing systems, checkpoints or settings. To [resume a run](custom_models.md#resume-a-run),
repeat the command with `--resume`. The CLI checks the model package version
and, for local weights, the checkpoint path, SHA-256 digest and requested
head. Keep provider-managed cached weights unchanged when resuming.

See [benchmark options](custom_models.md#benchmark-options), [progress reporting](custom_models.md#monitor-progress)
and the [CHGNet validation](validation.md) against the V2 workflow.

## Manual installation

For a new CPU environment, run the following in Bash. For a different
family, replace `"chgnet==0.4.2"` with its packages from the table
and change `--model` and `--name` accordingly.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r benchmark.py --torch-backend cpu "torch==2.8.0" "chgnet==0.4.2"
python benchmark.py --model chgnet --name chgnet-manual --quick
```

If you have a working GPU environment, keep your compatible PyTorch build,
add the [shared dependencies](installation.md#bring-your-own-model) and
the model package, then select `--device cuda:0` on the benchmark command.
