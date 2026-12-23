# RDF, pressure and VDOS panels (Figs. 3, 4, 5, S4 and S7)

`plot_rdf.py`, `plot_rdf_s4.py` and `plot_panels.py` draw each figure's lower panels into a scratch folder. `assemble_panels.py` combines them with the overview chart, panel (a), and writes the final PDFs to `figs_v2_torchsim/`. It also writes a preview, `panels.pdf`, and an upload archive, `panels_overleaf.zip`, which are not tracked.

| Figure | File under `figs_v2_torchsim/` | Tier mean in the annotations |
| --- | --- | --- |
| 3 | `rdf_accelerated/fig_3.pdf` | Class mean RDF error |
| 4 | `pressure_accelerated/figure_4.pdf` | Pressure MAE on the displayed system |
| 5 | `vdos_accelerated/figure_5.pdf` | Class mean VDOS error |
| S4 | `rdf_accelerated/figure_SI_4.pdf` | RDF error on Pt3Co at 300 K |
| S7 | `pressure_accelerated/figure_SI_6.pdf` | Pressure histogram error on the displayed system |

## Regeneration

Run from this directory. The scratch folder can be any empty directory.

```sh
LAYERS=$(mktemp -d)
for script in plot_rdf plot_rdf_s4 plot_panels; do
  uv run --no-project --python 3.12 --with matplotlib==3.11.2 python source/$script.py "$LAYERS"
done
uv run --no-project --python 3.12 --with pymupdf==1.26.5 python source/assemble_panels.py "$LAYERS"
```

`assemble_panels.py` checks each figure's page size, the legend and tier-mean annotations, and that the overview chart is unchanged.

## Inputs

- `source/rdf/rdf_scores.json` and `source/rdf/rdf_curves.npz`: RDF errors and curves for Fig. 3.
- `source/pt3co_rdf.npz` and `source/pt3co_rdf_errors.csv`: the 500-bin RDFs and errors for bulk Pt3Co at 300 K in Fig. S4.
- `source/pressure/` and `source/vdos/`: the selected systems, models, errors and curves for Figs. 4, S7 and 5.
- `originals/`: the overview charts as produced by the topic directories. For Figs. 4, 5 and S7 their vector content is kept unchanged. `plot_rdf.py` re-renders the Fig. 3 overview, and `assemble_panels.py` checks it against the original.

## Layout

The panel letters sit beside the class headings. The black curve shows the reference. Model curves and tier labels use green, orange, red and blue for Tiers 1 to 4. Solid lines identify the best model and dashed lines the worst, with the same line samples in the shared legend and beside the model names. The model names, errors and tier means appear above each plot. Each figure keeps the page size and typography of the original. `fit_heading` in `source/tier_style.py` keeps a long class heading, such as "Transition metal dichalcogenides", clear of its panel letter. Shorter headings stay centred.

Fig. S4 uses a compact shared legend, 12 pt labels and 8 pt annotations. The displayed radius starts at 2 Å. No nonzero bins are omitted, and all 500 bins contribute to each model error. The four tier means use all 17 eligible models for the displayed Pt3Co system.

## Data and display

The error calculations, the selection of representative systems, the eligibility criteria and the failure penalties follow the topic directories. The VDOS inputs retain the complete spectra, including the corrected Pt/water simulations, and the VDOS energy limits are unchanged. The pressure plots use the original 80-bin edges and density values, with the outer empty intervals trimmed for display. Fig. 4(e) shows the pressure intervals from −1.75 to 14.5 GPa and from 22 to 76.5 GPa on separate linear scales. The break spans an interval with no occupied bins.

For the SI hydrogen Tier 1 row, the original reference uses the first 420 of 1784 frames. This reference is kept separately as `f1_ref`. All pressure references paired with eligible predictions are identical within a system, so each plot draws the reference once. In Fig. 4 the Tier 2 hydrogen trajectory has no histogram overlap with the reference and is shown as the worst model only, following the MAE selection.
