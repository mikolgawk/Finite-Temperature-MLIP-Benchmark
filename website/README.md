# Dyna-Mat benchmark website

[Open the interactive benchmark](https://mikolgawk.github.io/Finite-Temperature-MLIP-Benchmark/) or build it locally and open `website/dist/index.html` in a browser. The single file contains the results, charts, styles and scripts. No local server, model weights, reference trajectories or network access are needed to explore it. Links to the paper, documentation and source tables open online.

## Build and check

From the repository root, use Python 3.10 or later. The build and tests use the standard library.

```bash
python3 website/build.py
python3 -m unittest website.test_site
```

For an optional browser preview over HTTP, run the following from the same directory and open [the local preview](http://127.0.0.1:8376/). Stop the server with Ctrl+C.

```bash
python3 -m http.server 8376 --bind 127.0.0.1 --directory website/dist
```

Edit `template.html`, `styles.css` or `app.js` and rebuild. The generated `dist/` directory is ignored by Git.

## Publishing

The [website workflow](../.github/workflows/pages.yml) tests each pull request. On pushes to `main`, it rebuilds the page and publishes changes to `gh-pages`. GitHub Pages serves the root of that branch. To retry publication, run [Interactive benchmark](https://github.com/mikolgawk/Finite-Temperature-MLIP-Benchmark/actions/workflows/pages.yml) manually on `main`.

## Review the results

- **Leaderboard** ranks 17 models for the selected systems. Filter by tier or model name without changing the ranks. Select a column heading to sort, or a model name to compare it with another model. On a phone, scroll across the table to see every metric.
- **Heatmap** colours each error column from purple (highest error) to yellow (lowest). The scale includes all 17 models even when filters are active. Cost dots show time per step per atom on a linear scale starting at zero.
- **By system** compares two models across the 14 systems. Select a system to rank the models on it.
- **Plots** shows the four Pareto plots for the full benchmark. Select a point to open the corresponding model.
- **Test your model** generates commands for all 14 paper systems, the 13 public systems or any individual system. The website does not receive checkpoints, start simulations or upload results.

### Running all systems

The command generator defaults to the 13 systems in the [Dyna-Mat v2 Zenodo release](https://doi.org/10.5281/zenodo.25730319). The CLI downloads the 242 MB HDF5 file on first use. Selecting all 14 systems adds a one-time import command for the original high-pressure hydrogen trajectory. Replace the example path with a local folder or ZIP containing the original files, or skip the import if they are already installed. For energy and force RMSE across the entire benchmark, [import all 14 labelled trajectories](../docs/reference_data.md#import-original-labelled-trajectories).

The check and run commands use the same explicit system keys. This prevents a full run from silently dropping unavailable systems and keeps the public selection at 13 even when hydrogen is installed. Look for `14/14 systems ready` or `13/13 systems ready` before launching MD. Each selection writes to a separate results directory (`my-model-all`, `my-model-public` or `my-model` for a single system). Use a new name if you change models or switch individual systems.

Each results section has a CSV download for the current selection. The **Data** menu links to Zenodo, source tables and the full JSON download. The JSON file includes all model–system records and the SHA-256 hashes of the source files.

## Sources and coverage

The build uses the [archived model and system tables](../paper_v2_configs/manuscript_figures/pareto_per_atom/source/), [Pareto points](../paper_v2_configs/manuscript_figures/pareto_per_atom/pareto_values.csv) and [system metadata](../paper_v2_configs/data/ref-trajs/md_metadata.json). It checks coverage, timing units, penalties, model means and the data behind the frontiers. The tests independently recompute Pareto membership and check the standalone document.

The full table uses the paper's model means. The [public subset](../docs/reference_data.md) and single-system views recompute RDF, VDOS and cost from the selected runs. The public subset includes 11 of 12 pressure systems because hydrogen is absent. The full benchmark also requires hydrogen for pressure and combined rankings. See the [comparison guide](../docs/plotting.md) for details.
