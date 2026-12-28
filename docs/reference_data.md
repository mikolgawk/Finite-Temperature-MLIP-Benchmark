# Reference data

The [quick test](../README.md#try-it-on-cpu) and [paper figure check](reproducing_paper.md)
need no trajectories. For a scored run, choose the data that covers your metrics.

| Goal | Required data |
| --- | --- |
| Run MD and measure timing, RDF, VDOS and pressure on 11 of the 14 paper systems | [Public release](#download-the-public-release). Pressure also requires a model that supplies stress. |
| Measure energy and force RMSE, run the remaining three systems or use the paper scripts | [Original trajectories](#import-original-labelled-trajectories) for the selected systems. Static RMSE requires their energy and force labels. |

The public release supports RDF and VDOS rankings against the paper models.
It covers 11 of 12 pressure systems, so the [comparison report](plotting.md#compare-your-model)
can show local pressure errors but cannot rank pressure or combined error
from public data alone.

## Download the public release

From the repository root, prepare silver and check the first frame on CPU.

```bash
uv run --script benchmark.py --download-data --system bulkAg
uv run --script benchmark.py --list-systems
uv run --script benchmark.py --model emt --device cpu --system bulkAg --check
```

The first command downloads one [204 MB HDF5 file](https://figshare.com/files/72655123)
for all systems and converts only silver. The last command tests the EMT
calculator without running MD. Expect `PUBLIC` in the listing, `skipped` for
labels and `OK` for the model predictions. The public file omits energy
and force labels. Default runs skip RMSE on public inputs. Explicit
`--metrics energy-force` requires labels for every selected system.

To prepare all compatible systems, allow about 1 GB of disk space and run

```bash
uv run --script benchmark.py --download-data
```

- With `--download-data` and no `--system`, a [model run](custom_models.md#run-full-length-md)
  uses the compatible public systems plus any available originals. Explicitly
  requesting an unavailable system gives an error.
- Without either flag, a scored run expects all 14 paper systems. Use
  `--system bulkAg bulkAu` to select specific downloaded systems. Use the
  complete key from `--list-systems` for ambiguous names such as `bulkLiMgAlZnSn`.
- `--list-systems` distinguishes `PUBLIC` conversions, `OK` original files
  and `MISSING` files. It does not validate labels. Use `--check` with
  your model to test the first frame.
- To store files elsewhere, add `--ref-root /path/to/ref-trajs` to the
  download, listing and benchmark commands. To convert an existing copy
  of the exact public archive, use `--download-data --data-source /path/to/file.h5`.

### Coverage and system selection

The CLI uses the public DynaMat v1.0 release listed by
[Matbench Discovery](https://github.com/janosh/matbench-discovery/blob/main/matbench_discovery/data-files.yml)
with this paper's [metadata](../paper_v2_configs/data/ref-trajs/md_metadata.json)
and system selection.

| System | Treatment |
| --- | --- |
| CuZrAl | Use the first 1,418 of 2,718 frames, ending before the discontinuity. |
| CuAu | Supply the original 1,105 frames at 1 fs. The public file has 625 frames at 2 fs. There is no reference stress. |
| Hydrogen and Pt/water | Both require originals. Hydrogen supplies the twelfth pressure reference. Pressure excludes Pt/water. |
| Five molecular crystals | Optional via `--include-molecular-crystals`. The public data lacks stress for these systems. They are outside the paper's comparison set. |

## Verification and storage

The downloader checks the archive size and [pinned SHA-256](../custom_model_evaluation/download.py).
During conversion it checks temperature, timestep, frame and atom counts,
coordinates, cells and available stress. By default it stores the archive
and each system's `public.extxyz` and `public.json` under
`paper_v2_configs/data/ref-trajs/.dynamat/`.

Repeat `--download-data` to retry a transfer or verify converted files
against their recorded hashes. Original `<system>/traj.extxyz` files take
precedence. The downloader preserves existing trajectories. Use a fresh
`--ref-root` if a file is damaged.

## Import original labelled trajectories

The repository includes metadata and an [isolated hydrogen reference](../paper_v2_configs/data/Hydrogen_E0/isolated_atom_H.extxyz).
The original labelled trajectories must be supplied separately. The importer
accepts a local folder or ZIP, a direct HTTP(S) directory or ZIP URL, or a
public SharePoint folder link.

```bash
uv run --script benchmark.py --download-data --data-source /path/to/ref-trajs.zip --system bulkAg
```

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
