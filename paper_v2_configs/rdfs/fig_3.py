#!/usr/bin/env python3
"""Combined figure for plot-2 and plot-3 same-simulation-length views.

The top two rows reproduce the per-system-type stacked RDF comparisons from
plot-2-same-simulation-length.py. The bottom row adds the global RDF-error bar
plot with tier medians from plot-3-same-simulation-length.py.

Requires: numpy, pandas, matplotlib, seaborn
"""

from __future__ import annotations

import argparse
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import gridspec
from matplotlib.lines import Line2D

import sys

PAPER_V2_CONFIG_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_V2_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_V2_CONFIG_DIR))
from model_display_names import MODEL_DISPLAY_NAMES, display_model_name, normalize_display_key
from paper_models import filter_paper_models, include_paper_model
from system_filters import add_molecular_crystal_option, include_system
from subplot_filters import (
    display_error_percent, display_full_error_legend, fit_subplot_legends,
    format_subplot_error_percent,
)
from md_success import torchsim_md_succeeded
from metric_sources import SOURCES, cohort_trajectory_path


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

# Use larger text than v1 so the stacked RDF panels stay readable in the paper.
FONT_SIZE = 12
LEGEND_FONT_SIZE = 8

RDF_STYLE = {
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
}
plt.rcParams.update(RDF_STYLE)

palette = sns.color_palette("deep")
CALCULATOR_DISPLAY_NAMES = MODEL_DISPLAY_NAMES


def normalize_model_name(name: str) -> str:
    normalized = str(name).strip().lower()
    normalized = normalized.replace("-force-only", "").replace("-stress", "")
    if normalized.endswith("-eager"):
        normalized = normalized.removesuffix("-eager")
    return normalize_display_key(normalized)


def display_name(model: str, source=None) -> str:
    return display_model_name(model, source=source)
EXCLUDED_MODELS = {"pet-mad"}

SYSTEMS = {
    "Pure metals": ["bulkAu_1500K_Kapil", "bulkAg_600K_Kapil", "bulkCu_1000K_Kapil"],
    "Perovskites": ["CsSnI3_500K_Ivor_VASP", "MAPbBr3_300K_Ivor_VASP"],
    "Metal dichalcogenides": ["bulkMoS2_300K_NO-VdW_J.Kioseoglou_VASP", "TiSe2_400K_Ivor_VASP"],
    "Metal alloys": ["bulkCuAu_500K-Artrith_VASP", "bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP", "bulkLiMgAlZnSn_600K_J_Schmidt_VASP", 
                     "bulkLiMgAlZnSn_900K_J_Schmidt_VASP", "bulkPt3Co_300K_J.Kioseoglou_VASP"],
    "Molecular crystals": [
        "picene_295K_Sharma_S",
        "tetracene_295K_Sharma_S",
        "anthracene_293K_Sharma_S",
        "naphthalene_295K_Sharma_S",
        "pentacene_295K_Sharma_S",
        
        
    ],
    "Metal-water interfaces": ["Pt111w24H2O_380K_Heenen_VASP"],
    "Hydrogen": ["H_1050K_Rupp_QE"],
}

TIER_1 = ["chgnet", "mace-mp-0", "mace-mp-0-compile", "grace-mp"]
TIER_2 = ["mace-mpa-0", "mace-mpa-0-compile", "orb-v2"]
TIER_3 = ["mattersim-v1-5M", "grace-oam", "eSEN-30M-OAM", "nequip", "eq-v2-M-omat", "pet-oam-xl", "grace-oam-compiled", "mattersim-v1-5M-compile", "pet-oam-xl-torchscript"]
TIER_4 = ["orb-v3-omat", "orb-v3-direct-omat", "pet-omat-xl", "pet-omat-xl-torchscript", "mace-mh-omat", "mace-mh-omat-compile", "uma-s-omat", "uma-s-omat-compile", "uma-s-omat-turbo", "uma-m-omat", "uma-m-omat-compile", "uma-m-omat-turbo"]

TIER_1_NORM = [normalize_model_name(model) for model in TIER_1]
TIER_2_NORM = [normalize_model_name(model) for model in TIER_2]
TIER_3_NORM = [normalize_model_name(model) for model in TIER_3]
TIER_4_NORM = [normalize_model_name(model) for model in TIER_4]

TIER_DEFS = [
    ("Tier 1", TIER_1, palette[2]),
    ("Tier 2", TIER_2, palette[1]),
    ("Tier 3", TIER_3, palette[3]),
    ("Tier 4", TIER_4, palette[0]),
]

def annotate_median(ax, x_center, y_value, y_text, fmt="{:.2f}%", color="black"):
    ax.annotate(
        fmt.format(y_value),
        xy=(x_center, y_value),
        xytext=(x_center, y_text),
        textcoords="data",
        ha="center",
        va="bottom",
        fontsize=FONT_SIZE,
        fontweight="bold",
        color=color,
        zorder=10,
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            linewidth=0.7,
            alpha=0.8,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def tier_center(start_idx, end_idx):
    return (start_idx + end_idx) / 2


def tier_label_y(y_max):
    return y_max * 1.15


def median_value_label_y(y_max):
    return y_max * 1.02



DEFAULT_RDF_CSV_DIR = SCRIPT_DIR / "results"
DEFAULT_RDF_MEANS_FILE = DEFAULT_RDF_CSV_DIR / "rdf_similarity_scores_same_simulation_length.csv"
DEFAULT_REF_BASE = DATA_DIR / "ref-trajs"
DEFAULT_MLIP_BASE = DATA_DIR / "mlip-trajs-20fs-tau"
DEFAULT_RDF_SAVE_DIR = DEFAULT_RDF_CSV_DIR / "rdf_same_simulation_length_saved"
DEFAULT_OUTPUT_FILE = SCRIPT_DIR / "plots" / "fig_3.pdf"
def load_rdf_csv(path: str):
    if not os.path.exists(path):
        return None
    try:
        arr = np.loadtxt(path, delimiter=",", skiprows=1)
        if arr.ndim == 1 and arr.size == 2:
            arr = arr.reshape(1, 2)
        return arr[:, 0], arr[:, 1]
    except Exception:
        return None


def _normalize_system_key(name: str) -> str:
    key = name.lower().replace("_no-vdw", "").replace("_vasp", "")
    return re.sub(r"[^a-z0-9]", "", key)


def _build_system_aliases(system: str) -> list[str]:
    aliases = {system}
    queue = [system]

    while queue:
        current = queue.pop()
        variants = set()

        if "_NO-VdW_" in current:
            variants.add(current.replace("_NO-VdW_", "_"))
        if "_NO-VdW" in current:
            variants.add(current.replace("_NO-VdW", ""))

        if current.endswith("_VASP"):
            variants.add(current[: -len("_VASP")])
        else:
            variants.add(f"{current}_VASP")

        for variant in variants:
            if variant and variant not in aliases:
                aliases.add(variant)
                queue.append(variant)

    return sorted(aliases, key=len)


@lru_cache(maxsize=None)
def resolve_saved_rdf_path(system: str, model_name: str | None, rdf_dir: str) -> Path | None:
    if model_name is None:
        base_dir = Path(rdf_dir) / "reference"
    else:
        mlip_dir = Path(rdf_dir) / "mlip"
        base_dir = mlip_dir / model_name
        if not base_dir.is_dir() and mlip_dir.is_dir():
            canonical_name = normalize_model_name(model_name)
            base_dir = next(
                (
                    candidate
                    for candidate in sorted(mlip_dir.iterdir())
                    if candidate.is_dir()
                    and normalize_model_name(candidate.name) == canonical_name
                ),
                base_dir,
            )
    if not base_dir.is_dir():
        return None

    aliases = _build_system_aliases(system)
    for alias in aliases:
        candidate = base_dir / f"{alias}.csv"
        if candidate.is_file():
            return candidate

    alias_norms = {_normalize_system_key(alias) for alias in aliases}
    csv_files = sorted(base_dir.glob("*.csv"))

    for candidate in csv_files:
        if _normalize_system_key(candidate.stem) in alias_norms:
            return candidate

    for candidate in csv_files:
        normalized = _normalize_system_key(candidate.stem)
        if any(normalized.startswith(alias_norm) or alias_norm.startswith(normalized) for alias_norm in alias_norms):
            return candidate

    return None


def load_overall_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Calculator" not in df.columns:
        raise ValueError("Missing column in overall RDF file: Calculator")
    df = filter_paper_models(df, source=path, model_column="Calculator")

    out = df[["Calculator"]].copy()
    out["Calculator"] = out["Calculator"].astype(str)
    excluded_models_lower = {model.lower() for model in EXCLUDED_MODELS}
    out = out[~out["Calculator"].str.lower().isin(excluded_models_lower)].copy()

    if "Mean RDF Error [%]" in df.columns:
        rdf_errors = pd.to_numeric(df["Mean RDF Error [%]"], errors="coerce")
    elif "Mean Similarity Score [%]" in df.columns:
        rdf_errors = 100.0 - pd.to_numeric(df["Mean Similarity Score [%]"], errors="coerce")
    else:
        raise ValueError("Overall RDF file must contain Mean RDF Error [%]")

    out["RDF Error [%]"] = rdf_errors
    return out.dropna(subset=["RDF Error [%]"]).reset_index(drop=True)


def load_model_errors(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        warnings.warn(f"Could not read {path}; skipping")
        return None

    if "System" not in df.columns:
        warnings.warn(f"Missing System column in {path}; skipping")
        return None

    if "RDF_Error" in df.columns:
        rdf_errors = pd.to_numeric(df["RDF_Error"], errors="coerce")
    elif "Similarity_Score" in df.columns:
        rdf_errors = 100.0 - pd.to_numeric(df["Similarity_Score"], errors="coerce")
    else:
        warnings.warn(f"Missing RDF_Error column in {path}; skipping")
        return None

    out = df[["System"]].copy()
    out["RDF_Error"] = rdf_errors
    return out.dropna(subset=["System", "RDF_Error"])


def find_model_error_means(system_list, csv_dir: Path):
    files = [
        f for f in os.listdir(csv_dir)
        if f.startswith("rdf_similarity_scores_same_simulation_length_") and f.endswith(".csv")
    ]
    model_means = {}
    for filename in files:
        model = filename.replace("rdf_similarity_scores_same_simulation_length_", "").replace(".csv", "")
        if not include_paper_model(model, source=csv_dir):
            continue
        path = csv_dir / filename
        df = load_model_errors(path)
        if df is None:
            continue

        subset = df[df["System"].isin(system_list)]
        model_means[normalize_model_name(model)] = (
            np.nan if subset.empty else subset["RDF_Error"].mean()
        )
    return model_means


def find_model_system_errors(system_name: str, csv_dir: Path):
    files = [
        f for f in os.listdir(csv_dir)
        if f.startswith("rdf_similarity_scores_same_simulation_length_") and f.endswith(".csv")
    ]
    model_errors = {}
    for filename in files:
        model = filename.replace("rdf_similarity_scores_same_simulation_length_", "").replace(".csv", "")
        if not include_paper_model(model, source=csv_dir):
            continue
        path = csv_dir / filename
        df = load_model_errors(path)
        if df is None:
            continue

        subset = df[df["System"] == system_name]
        model_errors[normalize_model_name(model)] = (
            np.nan if subset.empty else subset["RDF_Error"].mean()
        )
    return model_errors


def format_chemical_subscripts(name: str) -> str:
    name = re.sub(
        r"Pt(\d{3})w(\d+)H2O",
        r"Pt(\1) + \2 H$_{2}$O",
        name,
    )
    return re.sub(r"(?<=[A-Za-z])(\d+)", r"$_{\1}$", name)


def format_system_name(system_name: str) -> str:
    tokens = system_name.split("_")
    temp_value = None
    temp_idx = None

    for idx, token in enumerate(tokens):
        match = re.search(r"(\d+)K", token)
        if match:
            temp_value = match.group(1)
            temp_idx = idx
            break

    if temp_idx is None:
        base_name = system_name
    else:
        base_name = "_".join(tokens[:temp_idx])

    if base_name.startswith("bulk") and len(base_name) > 4:
        base_name = f"bulk {base_name[4:]}"

    base_name = format_chemical_subscripts(base_name)

    no_vdw = any("NO-VdW" in token for token in tokens)
    if temp_value is not None:
        suffix = f" ({temp_value} K"
        if no_vdw:
            # suffix += ", no vdW"
            suffix += ""
        suffix += ")"
        return f"{base_name}{suffix}"

    if no_vdw:
        # return f"{base_name} (no vdW)"
        return base_name
    return base_name


def load_saved_rdf(system: str, model_name: str | None, rdf_dir: str):
    csv_path = resolve_saved_rdf_path(system, model_name, rdf_dir)
    if csv_path is None:
        target_name = f"{system}/{model_name}" if model_name is not None else system
        warnings.warn(f"Saved RDF not found for {target_name} in {rdf_dir}")
        return None

    loaded = load_rdf_csv(str(csv_path))
    if loaded is not None:
        return loaded

    target_name = f"{system}/{model_name}" if model_name is not None else system
    warnings.warn(f"Saved RDF unreadable for {target_name}: {csv_path}")
    return None


def format_model_label(model_name: str, system_errors: dict[str, float], source=None) -> str:
    name = display_name(model_name, source=source)
    rdf_error = system_errors.get(model_name, np.nan)
    suffix = ""
    if np.isfinite(rdf_error):
        suffix = f" ({format_subplot_error_percent(rdf_error)})"
    return f"{name}{suffix}"


def tier_mean_rdf_error(tier_models, model_means: dict[str, float]) -> float:
    errors = []
    for model in tier_models:
        rdf_error = model_means.get(normalize_model_name(model), np.nan)
        if np.isfinite(rdf_error):
            errors.append(float(rdf_error))
    if not errors:
        return np.nan
    return float(np.nanmean(errors))


def pick_best_worst_models(
    system: str, tier_models, system_errors: dict[str, float], rdf_dir: str
) -> tuple[str | None, str | None]:
    """Select curves without changing the scores used in metric averages."""
    scored_models = []
    for model in tier_models:
        model = normalize_model_name(model)
        rdf_error = system_errors.get(model, np.nan)
        if not display_error_percent(rdf_error):
            continue
        if resolve_saved_rdf_path(system, model, rdf_dir) is None:
            continue
        scored_models.append((model, rdf_error))
    if not scored_models:
        return None, None
    scored_models.sort(key=lambda item: item[1])
    return scored_models[0][0], scored_models[-1][0]


def full_error_models_for_legend(
    system: str, tier_models, system_errors: dict[str, float], rdf_dir: str,
) -> list[str]:
    """Exclude failed MD and unusable cached curves from legend-only entries."""
    source = next((part for part in Path(rdf_dir).parts if part in SOURCES), None)
    models = []
    for raw_model in tier_models:
        model = normalize_model_name(raw_model)
        if not display_full_error_legend(system_errors.get(model, np.nan), has_data=True):
            continue
        curve_path = resolve_saved_rdf_path(system, model, rdf_dir)
        if curve_path is None:
            continue
        if source is not None and "torchsim" in source:
            trajectory = cohort_trajectory_path(DATA_DIR, source, system, curve_path.parent.name)
            if not torchsim_md_succeeded(trajectory):
                continue
        data = load_rdf_csv(str(curve_path))
        if data is None:
            continue
        radius, values = data
        if (radius.size < 2 or not np.isfinite(radius).all()
                or not np.isfinite(values).all()
                or np.sum(np.diff(radius) * (values[1:] + values[:-1]) / 2) <= 0):
            continue
        models.append(model)
    return models


def mean_system_rdf_error(system: str, rdf_csv_dir: Path, rdf_dir: str) -> float:
    """Include recorded failure penalties even when no RDF curve is cached."""
    system_errors = find_model_system_errors(system, rdf_csv_dir)
    errors = []
    for rdf_error in system_errors.values():
        if not np.isfinite(rdf_error):
            continue
        errors.append(float(rdf_error))

    if not errors:
        return np.nan

    return float(np.nanmean(errors))


def select_system_with_worst_mean_rdf_error(system_list, rdf_csv_dir: Path, rdf_dir: str):
    worst_choice = None
    for system in system_list:
        mean_error = mean_system_rdf_error(system, rdf_csv_dir, rdf_dir)
        if not np.isfinite(mean_error):
            continue

        if worst_choice is None or mean_error > worst_choice[0]:
            worst_choice = (mean_error, system)

    if worst_choice is None:
        return system_list[0]

    _, system = worst_choice
    return system


# Panel titles spell out the class name used in the paper. SYSTEMS keys stay as data labels.
SYSTEM_TYPE_TITLES = {"Metal dichalcogenides": "Transition metal dichalcogenides"}


def build_system_title(system_type: str, system_name: str) -> str:
    return f"{SYSTEM_TYPE_TITLES.get(system_type, system_type)}\n{system_name}"


def draw_overall_error_plot(ax, overall_df: pd.DataFrame, source=None) -> None:
    tier_order_norm = TIER_1_NORM + TIER_2_NORM + TIER_3_NORM + TIER_4_NORM
    df = overall_df.copy()
    df["calculator_norm"] = df["Calculator"].map(normalize_model_name)
    df["tier_order"] = df["calculator_norm"].apply(
        lambda x: tier_order_norm.index(x) if x in tier_order_norm else len(tier_order_norm)
    )
    df = df.sort_values("tier_order").reset_index(drop=True)

    models = df["Calculator"].to_list()
    model_norms = df["calculator_norm"].to_list()
    x_pos = np.arange(len(df), dtype=float)
    tier_colors = {
        "tier_1": palette[2],
        "tier_2": palette[1],
        "tier_3": palette[3],
        "tier_4": palette[0],
    }

    colors = []
    for model_norm in model_norms:
        if model_norm in TIER_1_NORM:
            colors.append(tier_colors["tier_1"])
        elif model_norm in TIER_2_NORM:
            colors.append(tier_colors["tier_2"])
        elif model_norm in TIER_3_NORM:
            colors.append(tier_colors["tier_3"])
        elif model_norm in TIER_4_NORM:
            colors.append(tier_colors["tier_4"])
        else:
            colors.append("#757575")

    ax.bar(x_pos, df["RDF Error [%]"], color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.text(0, 1.02, "(a)", transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_SIZE)
    ax.set_xlabel("Model")
    ax.set_ylabel("RDF error [%]")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([display_name(model, source=source) for model in models], rotation=45, ha="right", fontsize=FONT_SIZE)
    ax.grid(axis="y")

    def tier_median(tier_models: list[str]) -> float:
        values = df.loc[
            df["calculator_norm"].isin(tier_models), "RDF Error [%]"
        ]
        return float(np.nanmedian(values)) if not values.empty else np.nan

    t1_med = tier_median(TIER_1_NORM)
    t2_med = tier_median(TIER_2_NORM)
    t3_med = tier_median(TIER_3_NORM)
    t4_med = tier_median(TIER_4_NORM)

    print(f"Tier 1 median RDF error: {t1_med:.6f}%" if np.isfinite(t1_med) else "Tier 1 median RDF error: N/A")
    print(f"Tier 2 median RDF error: {t2_med:.2f}%" if np.isfinite(t2_med) else "Tier 2 median RDF error: N/A")
    print(f"Tier 3 median RDF error: {t3_med:.2f}%" if np.isfinite(t3_med) else "Tier 3 median RDF error: N/A")
    print(f"Tier 4 median RDF error: {t4_med:.2f}%" if np.isfinite(t4_med) else "Tier 4 median RDF error: N/A")

    finite_vals = df["RDF Error [%]"].to_numpy()
    med_vals = np.array([t1_med, t2_med, t3_med, t4_med])
    y_max = 1.0
    if np.isfinite(finite_vals).any():
        max_val = np.nanmax(np.concatenate([finite_vals[np.isfinite(finite_vals)], med_vals[np.isfinite(med_vals)]]))
        y_max = max(1.0, float(max_val))
        ax.set_ylim(0, y_max * 1.25)

    tier_ranges = []
    start = -0.5
    for index, (tier_models, median) in enumerate(zip(
        (TIER_1_NORM, TIER_2_NORM, TIER_3_NORM, TIER_4_NORM),
        (t1_med, t2_med, t3_med, t4_med),
    ), start=1):
        count = sum(model in tier_models for model in model_norms)
        if count:
            end = start + count
            tier_ranges.append((f"Tier {index}", tier_colors[f"tier_{index}"], median, start, end))
            start = end
    ax.set_xlim(-0.5, max(0.5, len(df) - 0.5))

    for _, _, _, _, boundary in tier_ranges[:-1]:
        ax.axvline(
            x=boundary,
            color="black",
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
        )

    for label, color, median, start, end in tier_ranges:
        center = (start + end) / 2
        ax.text(
            center,
            tier_label_y(y_max),
            label,
            ha="center",
            fontsize=FONT_SIZE,
            color=color,
        )
        if not np.isfinite(median):
            continue
        ax.hlines(
            median,
            xmin=start,
            xmax=end,
            colors=color,
            linestyles="--",
            linewidth=2,
            alpha=0.9,
        )
        annotate_median(
            ax,
            center,
            median,
            median_value_label_y(y_max),
            color=color,
        )


def plot_combined(
    overall_rdf_file: Path,
    rdf_csv_dir: Path,
    ref_base: str,
    mlip_base: str,
    rdf_dir: str,
    output: str,
    include_molecular_crystals: bool = False,
) -> None:
    overall_df = load_overall_scores(overall_rdf_file)
    tier_count = len(TIER_DEFS)

    system_groups = [(kind, systems) for kind, systems in SYSTEMS.items()
                     if include_system(kind, include_molecular_crystals)]
    n_panel_rows = int(np.ceil(len(system_groups) / 3))
    # Give the stacked RDF panels room for the larger fonts and legend boxes.
    fig = plt.figure(
        figsize=(3.53 * 3.15, 3.53 * (0.75 + 1.65 * n_panel_rows)),
        layout="constrained",
    )
    outer_gs = gridspec.GridSpec(
        1 + n_panel_rows,
        6,
        figure=fig,
        wspace=0.12,
        hspace=0.12,
        height_ratios=[0.9] + [1.65] * n_panel_rows,
    )
    panel_labels = ["(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"]

    for idx, (system_type, system_list) in enumerate(system_groups):
        panel_row_idx = 1 + idx // 3
        panel_col_idx = idx % 3
        panels_in_row = min(3, len(system_groups) - (idx // 3) * 3)
        start_col = 3 - panels_in_row + panel_col_idx * 2
        end_col = start_col + 2

        system = select_system_with_worst_mean_rdf_error(system_list, rdf_csv_dir, rdf_dir)
        system_display_name = format_system_name(system)

        sub_gs = outer_gs[panel_row_idx, start_col:end_col].subgridspec(tier_count, 1, hspace=0.05)
        is_left_col = (panel_col_idx == 0)
        is_right_col = (panel_col_idx == panels_in_row - 1)

        model_means = find_model_error_means(system_list, rdf_csv_dir)
        system_errors = find_model_system_errors(system, rdf_csv_dir)

        ref_data = load_saved_rdf(system, None, rdf_dir)
        if ref_data is None:
            for tier_idx in range(tier_count):
                rdf_ax = fig.add_subplot(sub_gs[tier_idx])
                rdf_ax.text(0.5, 0.5, "Reference RDF unavailable", ha="center", va="center", fontsize=FONT_SIZE)
                rdf_ax.axis("off")
            continue

        r_ref, g_ref = ref_data

        for tier_idx, (tier_label, tier_models, tier_color) in enumerate(TIER_DEFS):
            rdf_ax = fig.add_subplot(sub_gs[tier_idx])
            if tier_idx == 0:
                rdf_ax.set_title(build_system_title(system_type, system_display_name))
                rdf_ax.text(0.02, 0.95, panel_labels[idx], transform=rdf_ax.transAxes, ha="left", va="top", fontsize=FONT_SIZE)

            mean_rdf_error = tier_mean_rdf_error(tier_models, model_means)
            best_model, worst_model = pick_best_worst_models(
                system, tier_models, system_errors, rdf_dir
            )
            rdf_ax.plot(r_ref, g_ref, color="black", linewidth=2.0, label="Reference")

            if best_model:
                best_data = load_saved_rdf(system, best_model, rdf_dir)
                if best_data is not None:
                    rdf_ax.plot(
                        best_data[0],
                        best_data[1],
                        color=tier_color,
                        linewidth=1.6,
                        alpha=0.9,
                        linestyle="-",
                        label=format_model_label(best_model, system_errors, source=rdf_csv_dir),
                    )

            if worst_model and worst_model != best_model:
                worst_data = load_saved_rdf(system, worst_model, rdf_dir)
                if worst_data is not None:
                    rdf_ax.plot(
                        worst_data[0],
                        worst_data[1],
                        color=tier_color,
                        linewidth=1.4,
                        alpha=0.9,
                        linestyle="--",
                        label=format_model_label(worst_model, system_errors, source=rdf_csv_dir),
                    )

            rdf_ax.set_xlim(0, None)
            if is_right_col:
                rdf_ax.set_ylabel(tier_label)
                rdf_ax.yaxis.set_label_position("right")
            elif is_left_col:
                rdf_ax.set_ylabel("g(r)")
            else:
                rdf_ax.set_ylabel("")

            if tier_idx == len(TIER_DEFS) - 1:
                rdf_ax.set_xlabel("r [Å]")
            else:
                rdf_ax.set_xlabel("")
                rdf_ax.set_xticklabels([])
            rdf_ax.grid()

            handles, labels = rdf_ax.get_legend_handles_labels()
            for model in full_error_models_for_legend(system, tier_models, system_errors, rdf_dir):
                handles.append(Line2D([], [], color="none", linestyle="none"))
                labels.append(format_model_label(model, system_errors, source=rdf_csv_dir))
            if np.isfinite(mean_rdf_error):
                mean_handle = Line2D([], [], color="none", linestyle="none")
                handles.append(mean_handle)
                labels.append(f"{tier_label} mean RDF error: {mean_rdf_error:.1f}%")
            if handles:
                rdf_ax.legend(
                    handles,
                    labels,
                    loc="upper right",
                    # loc="best",
                    fontsize=LEGEND_FONT_SIZE,
                    handlelength=1.0,
                    handletextpad=0.3,
                    borderpad=0.2,
                    labelspacing=0.2,
                    borderaxespad=0.2,
                )

    overall_ax = fig.add_subplot(outer_gs[0, :])
    draw_overall_error_plot(overall_ax, overall_df, source=overall_rdf_file)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fit_subplot_legends(fig, outer_gs, first_panel_row=1)
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved combined RDF panel plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a combined figure from plot-2 and plot-3 same-simulation-length views."
    )
    parser.add_argument(
        "--overall-rdf-file",
        default=str(DEFAULT_RDF_MEANS_FILE),
        help="CSV containing Calculator and Mean RDF Error [%%].",
    )
    parser.add_argument(
        "--rdf-csv-dir",
        default=str(DEFAULT_RDF_CSV_DIR),
        help="Directory containing per-model same-simulation-length RDF error CSVs.",
    )
    parser.add_argument(
        "--ref-base",
        default=str(DEFAULT_REF_BASE),
        help="Unused legacy option. RDFs are loaded from precomputed CSV files.",
    )
    parser.add_argument(
        "--mlip-base",
        default=str(DEFAULT_MLIP_BASE),
        help="Unused legacy option. RDFs are loaded from precomputed CSV files.",
    )
    parser.add_argument(
        "--rdf-save-dir",
        default=str(DEFAULT_RDF_SAVE_DIR),
        help="Directory containing precomputed RDF CSV files.",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output plot file path.",
    )
    add_molecular_crystal_option(parser)
    args = parser.parse_args()

    plot_combined(
        overall_rdf_file=Path(args.overall_rdf_file),
        rdf_csv_dir=Path(args.rdf_csv_dir),
        ref_base=args.ref_base,
        mlip_base=args.mlip_base,
        rdf_dir=args.rdf_save_dir,
        output=args.output_file,
        include_molecular_crystals=args.include_molecular_crystals,
    )


if __name__ == "__main__":
    main()
