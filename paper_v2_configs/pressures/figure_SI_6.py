#!/usr/bin/env python3
"""Combined pressure figure for same-simulation-length percentage-error views.

The top row plots model-level pressure histogram error by tier. The lower
panels show the reference distribution and the best/worst model distribution
in each tier for one representative system of each system type.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns

from pressure_panel_style import annotate_tier_medians
from get_model_pressure_errors import (
    filter_completed_pressure_md_rows,
    load_pressure_per_frame_csv,
    normalize_model_name,
    parse_model_name,
    pressure_histogram_similarity,
    pressure_source,
    resolve_model_reference_pressure_file,
)

import sys

PAPER_V2_CONFIG_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_V2_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_V2_CONFIG_DIR))
from model_display_names import MODEL_DISPLAY_NAMES, display_model_name
from paper_models import filter_paper_models, include_paper_model
from system_filters import add_molecular_crystal_option
from metric_sources import cohort_model_files
from subplot_filters import (
    display_error_percent, fit_subplot_legends,
    format_subplot_error_percent,
)


FONT_SIZE = 10
LEGEND_FONT_SIZE = 6

plt.rcParams.update({
    "lines.markersize": 4,
    "lines.linewidth": 1.5,
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": LEGEND_FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "axes.grid": True,
    "grid.linewidth": 0.5,
    "grid.alpha": 1.0,
})

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PRESSURES_DIR = SCRIPT_DIR.parent / "data" / "results" / "same-simulation-length"
DEFAULT_REFERENCE_FILE = DEFAULT_PRESSURES_DIR / "reference_pressure_per_frame_same_simulation_length.csv"
DEFAULT_RANKING_FILE = DEFAULT_PRESSURES_DIR / "model_pressure_error_metric.csv"
DEFAULT_OUTPUT_FILE = SCRIPT_DIR / "plots" / "figure_SI_6.pdf"
PER_FRAME_SUFFIX = "_same-simulation-length_pressure_per_frame.csv"

palette = sns.color_palette("deep")
CALCULATOR_DISPLAY_NAMES = MODEL_DISPLAY_NAMES

SYSTEMS = {
    "Pure metals": ["bulkAu_1500K_Kapil", "bulkAg_600K_Kapil", "bulkCu_1000K_Kapil"],
    "Perovskites": ["CsSnI3_500K_Ivor_VASP", "MAPbBr3_300K_Ivor_VASP"],
    "Metal dichalcogenides": [
        "bulkMoS2_300K_NO-VdW_J.Kioseoglou_VASP",
        "TiSe2_400K_Ivor_VASP",
    ],
    "Metal alloys": [
        "bulkLiMgAlZnSn_900K_J_Schmidt_VASP",
        "bulkPt3Co_300K_J.Kioseoglou_VASP",
        "bulkCuAu_500K-Artrith_VASP",
        "bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP",
        "bulkLiMgAlZnSn_600K_J_Schmidt_VASP",
    ],
    "Molecular crystals": ["anthracene_293K_Sharma_S", "naphthalene_295K_Sharma_S", "pentacene_295K_Sharma_S", "picene_295K_Sharma_S", "tetracene_295K_Sharma_S"],
    "Hydrogen": ["H_1050K_Rupp_QE"],
}

# Panel titles spell out the class name used in the paper. SYSTEMS keys stay as data labels.
SYSTEM_TYPE_TITLES = {"Metal dichalcogenides": "Transition metal dichalcogenides"}

TIER_1 = ["chgnet", "mace-mp-0", "mace-mp-0-compile", "grace-mp"]
TIER_2 = ["mace-mpa-0", "mace-mpa-0-compile", "orb-v2"]
TIER_3 = ["mattersim-v1-5m", "grace-oam", "esen-30m-oam", "nequip", "eq-v2-m-omat", "pet-oam-xl", "grace-oam-compiled", "mattersim-v1-5m-compile", "pet-oam-xl-torchscript"]
TIER_4 = ["orb-v3-omat", "orb-v3-direct-omat", "pet-omat-xl", "pet-omat-xl-torchscript", "mace-mh-omat", "mace-mh-omat-compile", "uma-s-omat", "uma-s-omat-compile", "uma-s-omat-turbo", "uma-m-omat", "uma-m-omat-compile", "uma-m-omat-turbo"]
TIER_DEFS = [
    ("Tier 1", TIER_1, palette[2]),
    ("Tier 2", TIER_2, palette[1]),
    ("Tier 3", TIER_3, palette[3]),
    ("Tier 4", TIER_4, palette[0]),
]
TIER_ORDER = TIER_1 + TIER_2 + TIER_3 + TIER_4


def display_name(model: str, source: object | None = None) -> str:
    return display_model_name(model, source)


def format_error_value(error_percent: float | None) -> str:
    if error_percent is None or not np.isfinite(error_percent):
        return "n/a"
    return f"{error_percent:.1f}%"


def format_model_label(model: str, error_percent: float | None, prefix: str | None = None,
                       source: object | None = None) -> str:
    label = display_name(model, source)
    if prefix:
        label = f"{prefix}: {label}"
    if error_percent is None or not np.isfinite(error_percent):
        return label
    return f"{label} ({format_subplot_error_percent(error_percent)})"


def format_chemical_formula(formula: str) -> str:
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def format_system_name(system_name: str) -> str:
    tokens = system_name.split("_")
    temperature = None
    temperature_index = None
    for idx, token in enumerate(tokens):
        match = re.search(r"(\d+)K", token)
        if match:
            temperature = match.group(1)
            temperature_index = idx
            break

    base_name = system_name if temperature_index is None else "_".join(tokens[:temperature_index])
    if base_name.startswith("bulk") and len(base_name) > 4:
        base_name = f"bulk {base_name[4:]}"
    base_name = format_chemical_formula(base_name)
    if temperature is None:
        return base_name
    return f"{base_name} ({temperature} K)"


def get_tier_color(model: str):
    for _, tier_models, tier_color in TIER_DEFS:
        if model in tier_models:
            return tier_color
    return "#757575"


def make_bin_edges(reference_values: np.ndarray, candidates: Iterable[np.ndarray], bins: int) -> np.ndarray:
    arrays = [reference_values] + [values for values in candidates if values.size > 0]
    lo = min(float(np.min(values)) for values in arrays)
    hi = max(float(np.max(values)) for values in arrays)
    if not np.isfinite(lo) or not np.isfinite(hi):
        lo, hi = -1.0, 1.0
    if hi <= lo:
        hi = lo + 1e-6
    return np.linspace(lo, hi, bins + 1)


def pressure_error_percent(reference_values: np.ndarray, model_values: np.ndarray | None, bins: int) -> float:
    if model_values is None or reference_values.size == 0 or model_values.size == 0:
        return float("nan")
    score = pressure_histogram_similarity(reference_values, model_values, bins=bins)
    if not score:
        return float("nan")
    return float(score["pressure_error_percent"])


def mean_finite(values: Iterable[float | None]) -> float:
    finite_values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite_values:
        return float("nan")
    return float(np.mean(finite_values))


def choose_best_worst(
    tier_models: list[str],
    model_scores: dict[str, float],
) -> tuple[str | None, str | None, dict[str, float]]:
    scores = {
        model: score
        for model, score in model_scores.items()
        if model in tier_models and np.isfinite(score)
    }
    visible_scores = {
        model: score for model, score in scores.items() if display_error_percent(score)
    }
    if not visible_scores:
        return None, None, scores
    return (
        min(visible_scores, key=visible_scores.get),
        max(visible_scores, key=visible_scores.get),
        scores,
    )


def load_model_values(
    pressures_dir: Path, reference_file: Path | None = None,
    include_molecular_crystals: bool = False,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    model_values: dict[str, dict[str, np.ndarray]] = {}
    reference_values: dict[str, dict[str, np.ndarray]] = {}
    model_files = cohort_model_files(pressures_dir, f"*{PER_FRAME_SUFFIX}",
                                     lambda path: parse_model_name(path, PER_FRAME_SUFFIX))
    model_files = [path for path in model_files if not path.name.startswith("reference_")]
    if not model_files:
        raise FileNotFoundError(f"No model per-frame CSV files found in: {pressures_dir}")

    for model_file in model_files:
        model = parse_model_name(model_file, PER_FRAME_SUFFIX)
        if model not in TIER_ORDER or not include_paper_model(model, source=pressures_dir):
            continue
        try:
            matched_reference = resolve_model_reference_pressure_file(
                pressures_dir, model_file, reference_file, (DEFAULT_REFERENCE_FILE,)
            )
            model_df = load_pressure_per_frame_csv(model_file, include_molecular_crystals=include_molecular_crystals)
            model_df = filter_completed_pressure_md_rows(
                model_df, model, pressure_source(pressures_dir) or pressure_source(model_file),
            )
            reference_df = load_pressure_per_frame_csv(
                matched_reference, deduplicate_reference=True,
                include_molecular_crystals=include_molecular_crystals,
            )
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"[WARN] Skipping {model_file.name}: {exc}")
            continue
        def by_system(df: pd.DataFrame) -> dict[str, np.ndarray]:
            return {
                str(system): group["pressure_GPa"].to_numpy(dtype=float)
                for system, group in df.groupby("system", sort=False)
                if not group.empty
            }
        if not model_df.empty and not reference_df.empty:
            model_values[model] = by_system(model_df)
            reference_values[model] = by_system(reference_df)

    if not model_values:
        raise RuntimeError("No usable model/reference per-frame pairs could be loaded.")
    return model_values, reference_values


def collect_histogram_panels(
    pressures_dir: Path,
    reference_file: Path | None,
    bins: int,
    expected_models: Iterable[str],
    include_molecular_crystals: bool = False,
) -> list[tuple[str, str, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float], np.ndarray]]:
    model_values, reference_values = load_model_values(pressures_dir, reference_file, include_molecular_crystals=include_molecular_crystals)
    expected_models = [model for model in expected_models
                       if include_paper_model(model, source=pressures_dir)]
    panels = []
    for system_type, ordered_systems in SYSTEMS.items():
        system_scores: dict[str, dict[str, float]] = {}
        for system in ordered_systems:
            if not any(system in systems for systems in reference_values.values()):
                continue
            scores: dict[str, float] = {}
            for model in expected_models:
                reference = reference_values.get(model, {}).get(system)
                prediction = model_values.get(model, {}).get(system)
                error = (pressure_error_percent(reference, prediction, bins=bins)
                         if reference is not None else float("nan"))
                scores[model] = float(error) if np.isfinite(error) else 100.0
            if scores:
                system_scores[system] = scores

        if not system_scores:
            print(f"[INFO] Skipping system type without enough data: {system_type}")
            continue
        representative_system = max(
            system_scores, key=lambda system: mean_finite(system_scores[system].values())
        )
        references_by_model = {
            model: systems[representative_system]
            for model, systems in reference_values.items()
            if representative_system in systems
        }
        values_by_model = {
            model: systems[representative_system]
            for model, systems in model_values.items()
            if representative_system in systems and model in references_by_model
        }
        scores = system_scores[representative_system]
        if not values_by_model:
            continue
        edges = make_bin_edges(
            next(iter(references_by_model.values())),
            list(references_by_model.values()) + list(values_by_model.values()),
            bins=bins,
        )
        print(
            f"[INFO] Selected {representative_system} for {system_type}: "
            f"mean model pressure error = {format_error_value(mean_finite(scores.values()))} "
            f"across {len(scores)} models."
        )
        panels.append((
            system_type, representative_system, references_by_model,
            values_by_model, scores, edges,
        ))

    if not panels:
        raise RuntimeError("No system types have both reference and model pressure data for plotting.")
    return panels


def extract_overall_errors(
    ranking_df: pd.DataFrame, source: object | None = None,
) -> pd.DataFrame:
    if "model" not in ranking_df.columns:
        raise ValueError("Ranking CSV is missing required column: 'model'")
    candidates = [
        "final_mean_pressure_error_percent",
        "pressure_error_percent",
        "Pressure Error [%]",
    ]
    error_col = next((col for col in candidates if col in ranking_df.columns), None)
    if error_col is None:
        raise ValueError(
            "Ranking CSV must contain 'final_mean_pressure_error_percent' or "
            "'pressure_error_percent'."
        )

    df = filter_paper_models(ranking_df, source=source)[["model", error_col]].copy()
    df["model"] = df["model"].map(normalize_model_name)
    df["pressure_error_percent"] = pd.to_numeric(df[error_col], errors="coerce")
    df = df[df["model"].isin(TIER_ORDER)].dropna(subset=["pressure_error_percent"]).copy()
    df["tier_order"] = df["model"].map(TIER_ORDER.index)
    return df.sort_values("tier_order").reset_index(drop=True)


def draw_overall_pressure_error_plot(ax, ranking_df: pd.DataFrame, panel_label: str,
                                   source: object | None = None) -> None:
    df = extract_overall_errors(ranking_df, source=source)
    if df.empty:
        raise ValueError("No tier-listed models with valid pressure errors found to plot.")

    models = df["model"].to_list()
    x = np.arange(len(models))
    values = df["pressure_error_percent"].to_numpy(dtype=float)
    ax.bar(
        x,
        values,
        width=0.65,
        color=[get_tier_color(model) for model in models],
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.text(0.01, 0.95, panel_label, transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel("Model")
    ax.set_ylabel("Pressure hist. error [%]")
    ax.set_xticks(x)
    ax.set_xticklabels([display_name(model, source).replace(" (", "\n(", 1)
                        for model in models], rotation=45, rotation_mode="anchor",
                       ha="right", multialignment="right")
    ax.grid(axis="y")

    boundaries: list[tuple[str, list[str], object, int, int, float]] = []
    start = 0
    for tier_label, tier_models, color in TIER_DEFS:
        tier_df = df[df["model"].isin(tier_models)]
        count = len(tier_df)
        if count:
            median = float(tier_df["pressure_error_percent"].median())
            boundaries.append((tier_label, tier_models, color, start, start + count - 1, median))
            start += count

    print(
        "Pressure error medians -> "
        + ", ".join(f"{label}: {format_error_value(median)}" for label, _, _, _, _, median in boundaries)
    )

    ax.set_ylim(0, max(float(np.max(values)), 1.0) * 1.35)

    for idx, (label, _, color, first, last, median) in enumerate(boundaries):
        if idx < len(boundaries) - 1:
            ax.axvline(last + 0.5, color="black", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.hlines(median, first - 0.5, last + 0.5, colors=color, linestyles="--", linewidth=2)

    annotate_tier_medians(
        [ax], [(label, first, last + 1, median, color)
               for label, _, color, first, last, median in boundaries],
        maximum=float(values.max()), font_size=FONT_SIZE, format_value=format_error_value,
    )

    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune="both"))


def plot_combined(
    pressures_dir: Path,
    reference_file: Path | None,
    ranking_df: pd.DataFrame,
    bins: int,
    output: Path,
    include_molecular_crystals: bool = False,
) -> None:
    ranking_df = filter_paper_models(ranking_df, source=pressures_dir)
    overall_errors = extract_overall_errors(ranking_df, source=pressures_dir)
    expected_models = overall_errors["model"].drop_duplicates().tolist()
    panels = collect_histogram_panels(
        pressures_dir, reference_file, bins, expected_models,
        include_molecular_crystals=include_molecular_crystals,
    )
    n_hist_cols = 3
    n_hist_rows = int(np.ceil(len(panels) / n_hist_cols))
    # Use v1's canvas and spacing, retaining the centered three-column layout.
    fig = plt.figure(figsize=(3.53 * 3.0, 3.53 * (0.75 + 1.4 * n_hist_rows)))
    outer_gs = gridspec.GridSpec(
        nrows=n_hist_rows + 2,
        ncols=n_hist_cols * 2,
        figure=fig,
        height_ratios=[0.78, 0.38] + [1.15] * n_hist_rows,
        hspace=0.48,
        wspace=0.30,
    )
    panel_labels = [f"({chr(97 + idx)})" for idx in range(len(panels) + 1)]

    overall_ax = fig.add_subplot(outer_gs[0, :])
    draw_overall_pressure_error_plot(overall_ax, ranking_df, panel_labels[0], pressures_dir)

    for idx, (system_type, system, references_by_model, values_by_model, model_scores, edges) in enumerate(panels):
        visible_models = {
            model for model in values_by_model
            if display_error_percent(model_scores.get(model, np.nan))
        }
        edges = make_bin_edges(
            next(iter(references_by_model.values())),
            [array for model in visible_models
             for array in (references_by_model[model], values_by_model[model])],
            bins,
        )
        row = idx // n_hist_cols + 2
        col = idx % n_hist_cols
        hist_grid_row = idx // n_hist_cols
        bottom_row = hist_grid_row == n_hist_rows - 1
        panels_in_row = min(n_hist_cols, len(panels) - hist_grid_row * n_hist_cols)
        start_col = n_hist_cols - panels_in_row + col * 2
        panel_spec = outer_gs[row, start_col:start_col + 2]
        sub_gs = gridspec.GridSpecFromSubplotSpec(
            nrows=len(TIER_DEFS),
            ncols=1,
            subplot_spec=panel_spec,
            hspace=0.05,
        )

        panel_ax = fig.add_subplot(panel_spec, frame_on=False)
        panel_ax.tick_params(labelcolor="none", top=False, bottom=False, left=False, right=False)
        panel_ax.grid(False)
        panel_ax.set_ylabel("Density" if col == 0 else "", labelpad=8)
        panel_ax.set_xlabel("Pressure [GPa]" if bottom_row else "", labelpad=18)

        for tier_idx, (tier_label, tier_models, tier_color) in enumerate(TIER_DEFS):
            ax = fig.add_subplot(sub_gs[tier_idx])
            if tier_idx == 0:
                ax.set_title(
                    f"{SYSTEM_TYPE_TITLES.get(system_type, system_type)}\n"
                    f"{format_system_name(system)}"
                )
                ax.text(
                    0.02,
                    0.95,
                    panel_labels[idx + 1],
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                )

            best, worst, scores = choose_best_worst(tier_models, model_scores)
            reference_choices = (
                (best, "Reference (best)", "-"),
                (worst, "Reference (worst)", "--"),
            )
            if best is None:
                reference_model = next(
                    (model for model in tier_models if model in references_by_model),
                    next(iter(references_by_model), None),
                )
                reference_choices = ((reference_model, "Reference", "-"),)
            for model, label, style in reference_choices:
                if model is None or model not in references_by_model:
                    continue
                if model == best and style == "--":
                    continue
                ax.hist(
                    references_by_model[model], bins=edges, density=True,
                    histtype="step", color="black", linewidth=1.5,
                    linestyle=style, label=label if best != worst else "Reference",
                )
            if best is not None and best in values_by_model:
                prefix = "Best/worst" if best == worst else "Best"
                ax.hist(
                    values_by_model[best],
                    bins=edges,
                    density=True,
                    histtype="step",
                    color=tier_color,
                    linewidth=1.5,
                    label=format_model_label(best, scores.get(best), prefix, pressures_dir),
                )
            if worst is not None and worst != best and worst in values_by_model:
                ax.hist(
                    values_by_model[worst],
                    bins=edges,
                    density=True,
                    histtype="step",
                    color=tier_color,
                    linewidth=1.5,
                    linestyle="--",
                    label=format_model_label(worst, scores.get(worst), "Worst", pressures_dir),
                )

            if col == panels_in_row - 1:
                ax.set_ylabel(tier_label, labelpad=2)
                ax.yaxis.set_label_position("right")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("")
            if tier_idx != len(TIER_DEFS) - 1:
                ax.tick_params(labelbottom=False)

            handles, labels = ax.get_legend_handles_labels()
            if handles:
                handles.append(Line2D([], [], color="none", linestyle="none", linewidth=0))
                labels.append(f"{tier_label} mean error: {format_error_value(mean_finite(scores.values()))}")
                ax.legend(
                    handles,
                    labels,
                    loc="upper right",
                    fontsize=LEGEND_FONT_SIZE,
                    handlelength=1.0,
                    handletextpad=0.3,
                    borderpad=0.2,
                    labelspacing=0.2,
                    borderaxespad=0.2,
                )
            ax.grid(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=1, prune="both"))
            ax.tick_params(axis="y", labelsize=FONT_SIZE, pad=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    fit_subplot_legends(fig, outer_gs, first_panel_row=2)
    plt.savefig(output, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved combined pressure panel plot to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a combined pressure percentage-error figure for same-simulation-length data."
    )
    parser.add_argument(
        "--pressures-dir",
        type=Path,
        default=DEFAULT_PRESSURES_DIR,
        help="Directory with model per-frame pressure CSV files.",
    )
    parser.add_argument(
        "--reference-file",
        default=None,
        help="Optional explicit path to the reference per-frame pressure CSV.",
    )
    parser.add_argument(
        "--ranking-file",
        type=Path,
        default=DEFAULT_RANKING_FILE,
        help="CSV with model-level regular pressure error percentages.",
    )
    parser.add_argument("--bins", type=int, default=80, help="Number of shared histogram bins.")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Output plot file path.",
    )
    add_molecular_crystal_option(parser)
    args = parser.parse_args()

    if not args.pressures_dir.is_dir():
        raise NotADirectoryError(f"Pressures directory not found: {args.pressures_dir}")
    if not args.ranking_file.is_file():
        raise FileNotFoundError(f"Ranking CSV not found: {args.ranking_file}")
    if args.bins < 2:
        raise ValueError("--bins must be >= 2")

    reference_file = Path(args.reference_file) if args.reference_file else None
    ranking_df = pd.read_csv(args.ranking_file)
    plot_combined(args.pressures_dir, reference_file, ranking_df, args.bins, args.output_file, include_molecular_crystals=args.include_molecular_crystals)


if __name__ == "__main__":
    main()
