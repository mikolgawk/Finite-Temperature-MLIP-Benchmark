# Reference data

[`--download-data`](#download-the-public-release) fetches
[Dyna-Mat v2 from Zenodo](https://doi.org/10.5281/zenodo.25730319) by default.
The release contains **223,013 frames from 13 of the 14 paper systems**. It
omits the pre-existing high-pressure hydrogen trajectory and all reference
energy and force labels. The [quick test](../README.md#try-it-on-cpu) and
[figure checks](reproducing_paper.md) need no reference download.

| Goal | Inputs |
| --- | --- |
| Run MD, measure timing and rank RDF and VDOS | Zenodo covers 13 systems. The report compares models on the same systems. |
| Measure pressure errors | Zenodo covers 11 systems. Your model must provide stress. |
| Rank pressure and combined error against paper models | Add the original high-pressure hydrogen trajectory. Pressure ranks require 12 eligible systems and combined ranks require all 14 paper systems. |
| Measure energy and force RMSE or run the paper scripts | Supply [original labelled trajectories](#import-original-labelled-trajectories) for the selected systems. |

## Download the public release

From the repository root, run the following commands with [uv](installation.md).
The first downloads and verifies `dynamat-v2.h5` (242 MB) and prepares the
reference trajectories. Allow about 1.5 GB of disk space including conversions.

```bash
uv run --script benchmark.py --download-data
uv run --script benchmark.py --list-systems
```

In a fresh checkout, expect 13 `PUBLIC` entries and one `MISSING` entry for
high-pressure hydrogen. `OK` identifies an original trajectory. The listing
shows availability only. To check a model on the first frame of each available
system, keep `--download-data` in your command.

```bash
python3 benchmark.py --model chgnet --auto-env --download-data --check
```

For a [full run](custom_models.md#run-full-length-md), replace `--check` with
`--compare`. Public inputs skip static RMSE by default. Explicit
`--metrics energy-force` requires labels for every selected system.

### Coverage and system selection

- Add `--system bulkAg` or `--system bulkAg bulkAu` to limit conversion and
  evaluation. The initial download is the same size. For names with two
  temperatures such as `bulkLiMgAlZnSn`, use the full key from `--list-systems`.
- Without `--system`, `--download-data` uses available originals and fills
  missing systems from the selected archive. It skips unavailable systems.
  Explicitly requesting an unavailable system gives an error.
- With neither flag, a scored run expects all 14 paper systems. To run
  all 14, [import hydrogen](#import-original-labelled-trajectories) first,
  then use the default `--download-data` command to fill the other 13.
- CuZrAl uses the first 1,418 contiguous frames of the 2,718-frame source.
  CuAu uses 1,105 frames at 1 fs and lacks reference stress.
  [Pt/water](running_md.md#pt-and-water) retains its masses and fixed Pt layer.
  Pressure scoring excludes CuAu and Pt/water.

## Import the 13-system v2 HDF5

If you already have the [Zenodo file](https://doi.org/10.5281/zenodo.25730319),
use a fresh reference directory. The repository includes the necessary
[metadata](../paper_v2_configs/data/ref-trajs/md_metadata.json).

```bash
uv run --script benchmark.py --download-data --data-source /path/to/dynamat-v2.h5 --ref-root ./paper-references
uv run --script benchmark.py --ref-root ./paper-references --list-systems
```

Keep `--ref-root ./paper-references` for later runs. If you also downloaded
Zenodo's `md_metadata.json`, you can add `--metadata /path/to/md_metadata.json`
to select just those 13 systems without `--download-data`.

## Other data sources

`--data-source zenodo` explicitly selects the default archive. To use the
older [Matbench Discovery archive](https://github.com/janosh/matbench-discovery/blob/main/matbench_discovery/data-files.yml)
(204 MB), select `--data-source matbench`. It covers 11 paper systems.
It omits high-pressure hydrogen and Pt/water, and its 625-frame CuAu
trajectory at 2 fs is incompatible with the paper settings.

```bash
uv run --script benchmark.py --download-data --data-source matbench --include-molecular-crystals
```

This also prepares five optional molecular crystals outside the paper
benchmark. They have no reference stress. Keep all three flags on your
model command to run the same selection.

## Verification and storage

The downloader verifies the archive size and [SHA-256](../custom_model_evaluation/download.py).
During conversion it checks temperature, timestep, frame and atom counts,
coordinates, cells and available stress. It restores the original eight-decimal
coordinates in the Zenodo release.

The default reference directory is `paper_v2_configs/data/ref-trajs/`. Use
`--ref-root DIR` on all commands to store references elsewhere.

| Source | Archive under the reference directory | Converted files and verification records |
| --- | --- | --- |
| Zenodo | `.dynamat/v2/dynamat-v2.h5` | `.dynamat/v2/<system>/public.extxyz` and `public.json` |
| Matbench Discovery | `.dynamat/dynamat-72655123.h5` | `.dynamat/<system>/public.extxyz` and `public.json` |

Without `--download-data`, the CLI looks for an original `<system>/traj.extxyz`
first, then the Zenodo conversion, then the Matbench conversion. Repeat the
download command to retry a transfer or check converted files against their
recorded hashes. If a file is damaged, choose a fresh `--ref-root`.

Credit the Dyna-Mat benchmark contributors when sharing the
[Zenodo dataset](https://doi.org/10.5281/zenodo.25730319) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Link to the
source and licence and indicate any changes.

## Import original labelled trajectories

The repository includes metadata and an [isolated hydrogen reference](../paper_v2_configs/data/Hydrogen_E0/isolated_atom_H.extxyz).
The original labelled trajectories must be supplied separately. The importer
accepts a local folder or ZIP, a direct HTTP(S) directory or ZIP URL, or a
public SharePoint folder link.

```bash
uv run --script benchmark.py --download-data --data-source /path/to/ref-trajs.zip --system bulkAg
```

To add high-pressure hydrogen alone, replace `bulkAg` with `H_1050K_Rupp_QE`.
The isolated atom file in the repository is only used for the energy offset.

Use the exact directory names in the metadata, for example
`bulkAg_600K_Kapil/traj.extxyz`. Omit `--system` to import all 14 paper
systems from a complete source. The [paper scripts](running_md.md) expect
these directories under `paper_v2_configs/data/ref-trajs/`. The CLI can
also read an existing tree directly with `--ref-root`.

The importer checks the extended XYZ structure and any known digest.
For CuZrAl it accepts either verified length and installs only the curated
prefix. A `structure only` result cannot establish provenance or label
availability. For static RMSE, check for `REF_energy` and `REF_forces`
or ASE-readable energy and force results. Labelled molecular crystals
also require `isolated_atom_C.extxyz` and `isolated_atom_H.extxyz` under
`naphthalene_295K_Sharma_S/`.
