# Accelerated TorchSim MD with untimed warmup

This directory copies the TorchSim runners from `../md_accelerated/` and gives
every model one untimed energy/force evaluation per system before MD timing.
The original runners are unchanged.

Run all models:

```bash
./torchsim-scripts/run_all_md.sh
```

See [runner documentation](torchsim-scripts/README.md) for timing policy,
requirements, failure handling, and separate output paths.

Molecular crystals are skipped before structure loading, warmup, and output
creation: anthracene, naphthalene, pentacene, picene, and tetracene. This matches
the existing benchmark analysis filter and leaves 14 of the 19 metadata systems.
