#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "seaborn>=0.13",
# ]
# ///
"""Create separate 1x3 correlation panels for RDF, pressure, and VDOS errors.

Rows:
1) RDF error
2) Pressure histogram error
3) VDOS error

Columns:
1) Force RMSE
2) F1 score
3) k_SRME score

Like Figure 6, each model's metric means include only completed MD runs that
are not registered as physically unstable. Genuine 100% errors from stable
runs remain included. Benchmark metric CSVs retain their failure penalties.

Use --exclude-hydrogen for an additional set excluding hydrogen from force RMSE,
RDF, pressure, and VDOS means. F1 and k_SRME scores keep their original values.
The legacy --exclude-hydrogen-force-rmse option and _no_hydrogen_force_rmse
output suffix remain supported.
Add --exclude-pt-water to also exclude Pt+H2O from the metric averages.
"""

# Standalone scripts add the shared v2 helper directory before importing it.
# ruff: noqa: E402

from __future__ import annotations

import argparse
from pathlib import Path
import string

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import sys

PAPER_V2_CONFIG_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_V2_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_V2_CONFIG_DIR))
from model_display_names import MODEL_DISPLAY_NAMES, display_model_name, normalize_display_key
from paper_models import filter_paper_models
from matbench_scores import matbench_model_key
from correlation_labels import inward_label_offset
from md_success import torchsim_md_succeeded
from metric_sources import cohort_trajectory_path
from system_filters import filter_pressure_systems, is_metal_water_interface, is_molecular_crystal
if __package__:
    from ._stable_md_inputs import StableMDFilter
else:
    from _stable_md_inputs import StableMDFilter


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR.parent
DEFAULT_SOURCE = "mlip-trajs-torchsim-eager"
SOURCES = (
    "mlip-trajs-ase",
    "mlip-trajs-torchsim-eager",
    "mlip-trajs-ase-accelerated",
    "mlip-trajs-torchsim-accelerated",
)
DEFAULT_PRESSURE_FILE = (
    CONFIG_DIR / "pressures" / "results" / "model_pressure_error_metric.csv"
)
DEFAULT_SCORE_DIR = CONFIG_DIR / "data" / "matbench-scores"
NO_HYDROGEN_FORCE_SUFFIX = "_no_hydrogen_force_rmse"
NO_PT_WATER_SUFFIX = "_no_pt_water"
NO_HYDROGEN_PT_WATER_SUFFIX = "_no_hydrogen_no_pt_water"
SYSTEM_ID_COLUMNS = (
    "system", "System", "structure", "reference_key", "trajectory", "trajectory_file",
    "system_type", "sys_type",
)
SYSTEM_ROW_COLUMNS = tuple(
    column for column in SYSTEM_ID_COLUMNS if column not in {"system_type", "sys_type"}
)
RDF_SYSTEM_FILE_PREFIX = "rdf_similarity_scores_same_simulation_length_"
SYSTEM_METRIC_FILES = {
    "pressure": "pressure_system_model_mean_similarity_same_simulation_length.csv",
    "VDOS": "vdos_system_model_mean_ev_normalized_same_simulation_length.csv",
}


def add_force_rmse_exclusion_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--exclude-hydrogen",
        "--exclude-hydrogen-force-rmse",
        dest="exclude_hydrogen_force_rmse",
        action="store_true",
        help=(
            "Exclude hydrogen from per-system force RMSE, RDF, pressure, and VDOS "
            "averages. F1 and k_SRME scores are unchanged."
        ),
    )
    parser.add_argument(
        "--exclude-pt-water",
        action="store_true",
        help=(
            "Exclude Pt+H2O from per-system force RMSE, RDF, and VDOS averages. "
            "Pressure already excludes it. Combine with --exclude-hydrogen to "
            "exclude both systems. F1 and k_SRME scores are unchanged."
        ),
    )


def correlation_output_path(
    stem: str, exclude_hydrogen: bool, exclude_pt_water: bool = False,
) -> Path:
    if exclude_pt_water:
        suffix = NO_HYDROGEN_PT_WATER_SUFFIX if exclude_hydrogen else NO_PT_WATER_SUFFIX
    else:
        suffix = NO_HYDROGEN_FORCE_SUFFIX if exclude_hydrogen else ""
    return SCRIPT_DIR / "plots" / f"{stem}{suffix}.pdf"


def exclusion_label(exclude_hydrogen: bool, exclude_pt_water: bool) -> str:
    names = []
    if exclude_hydrogen:
        names.append("hydrogen")
    if exclude_pt_water:
        names.append("Pt+H₂O")
    return " and ".join(names)


def force_rmse_axis_label(
    exclude_hydrogen: bool = False, exclude_pt_water: bool = False,
) -> str:
    if exclude_pt_water:
        excluded = exclusion_label(exclude_hydrogen, exclude_pt_water)
        return f"Force RMSE\n(without {excluded})\n" + r"[eV/$\AA{}$]"
    if exclude_hydrogen:
        return "Force RMSE (without hydrogen)\n" + r"[eV/$\AA{}$]"
    return r"Force RMSE [eV/$\AA{}$]"


def error_axis_label(
    label: str, exclude_hydrogen: bool = False, exclude_pt_water: bool = False,
) -> str:
    if exclude_pt_water:
        excluded = exclusion_label(exclude_hydrogen, exclude_pt_water)
        return f"{label.removesuffix(' [%]')}\n(without {excluded}) [%]"
    if exclude_hydrogen:
        return f"{label.removesuffix(' [%]')} (without hydrogen)\n[%]"
    return label


def is_hydrogen_system(value) -> bool:
    """Recognize the hydrogen benchmark by type, short name, or trajectory path."""
    path = Path(str(value).strip().lower().replace(chr(92), "/"))
    name = path.parent.name if path.suffix in {
        ".extxyz", ".xyz", ".h5", ".hdf5", ".traj", ".csv",
    } else path.name
    return name.split("_", 1)[0] in {"h", "hydrogen"}

# Keep v1's font scale at paper width; extra height separates dense model clusters.
FONT_SIZE = 12
LEGEND_FONT_SIZE = 12
SPLIT_FIGSIZE = (3.53 * 3, 9.0)

plt.rcParams.update(
    {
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
)

palette = sns.color_palette("deep")
CALCULATOR_DISPLAY_NAMES = MODEL_DISPLAY_NAMES


def normalize_model_name(name: str) -> str:
    key = str(name).strip().lower()
    key = key.replace("-force-only", "").replace("-stress", "")
    if key.endswith("-eager"):
        key = key.removesuffix("-eager")
    return normalize_display_key(key)


def display_name(model: str, source: str | Path | None = None) -> str:
    return display_model_name(model, source=source)


EXCLUDED_MODELS = {"pet-mad"}

TIER_1_MODELS = ["chgnet", "mace-mp-0", "mace-mp-0-compile", "grace-mp"]
TIER_2_MODELS = ["mace-mpa-0", "mace-mpa-0-compile", "orb-v2"]
TIER_3_MODELS = [
    "mattersim-v1-5m",
    "grace-oam",
    "esen-30m-oam",
    "nequip",
    "eq-v2-m-omat",
    "pet-oam-xl",
    "grace-oam-compiled",
    "mattersim-v1-5m-compile",
    "pet-oam-xl-torchscript",
]
TIER_4_MODELS = [
    "orb-v3-omat",
    "orb-v3-direct-omat",
    "pet-omat-xl",
    "pet-omat-xl-torchscript",
    "mace-mh-omat",
    "mace-mh-omat-compile",
    "uma-s-omat",
    "uma-s-omat-compile",
    "uma-s-omat-turbo",
    "uma-m-omat",
    "uma-m-omat-compile",
    "uma-m-omat-turbo",
]


def source_paths(source: str) -> tuple[Path, Path, Path]:
    """Return source-specific force-RMSE, RDF, and VDOS inputs."""
    return (
        CONFIG_DIR / "e_f_rmses" / "results" / source / "mean_metrics_by_model.csv",
        CONFIG_DIR
        / "rdfs"
        / "results"
        / source
        / "rdf_similarity_scores_same_simulation_length.csv",
        SCRIPT_DIR
        / "results"
        / source
        / "vdos_model_mean_ev_normalized_same_simulation_length.csv",
    )


def source_pressure_provenance(source: str) -> tuple[str, str]:
    backend = "torchsim" if "torchsim" in source else "ase"
    mode = "md_accelerated" if source.endswith("-accelerated") else "md_eager"
    return backend, mode


def pick_first_column(df: pd.DataFrame, candidates: list[str], description: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Missing {description}. Expected one of: {', '.join(candidates)}. "
        f"Found columns: {list(df.columns)}"
    )


def values_to_percent(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.dropna().empty:
        return values
    if float(values.max()) <= 1.5:
        return values * 100.0
    return values


def metric_values_to_percent(series: pd.Series, column: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if "percent" in column.lower() or "[%]" in column or column in {"RDF_Error", "Similarity_Score"}:
        return values
    return values_to_percent(values)


def aggregate_models(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("calculator", as_index=False).mean(numeric_only=True)


def aggregate_system_metrics(frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Weight each system equally, including when an input has multiple pairs."""
    system_column = next((column for column in SYSTEM_ROW_COLUMNS if column in raw), None)
    if system_column is not None:
        frame = frame.copy()
        frame["_system"] = raw[system_column].astype(str)
        frame = frame.groupby(["calculator", "_system"], as_index=False).mean(numeric_only=True)
    return aggregate_models(frame)


def metric_rows_excluding_systems(
    frame: pd.DataFrame, *, description: str, source: str | None,
    exclude_hydrogen: bool = False, exclude_pt_water: bool = False,
) -> pd.DataFrame:
    """Remove selected systems and crystals while retaining failure penalties."""
    if not any(column in frame for column in SYSTEM_ROW_COLUMNS):
        raise ValueError(
            f"Excluding benchmark systems requires per-system {description} rows with system "
            "identifiers; a model-summary CSV cannot be filtered."
        )
    if source is not None and "source" in frame:
        frame = frame.loc[frame["source"] == source].copy()
    excluded = pd.Series(False, index=frame.index)
    for column in SYSTEM_ID_COLUMNS:
        if column in frame:
            if exclude_hydrogen:
                excluded |= frame[column].map(is_hydrogen_system)
            if exclude_pt_water:
                excluded |= frame[column].map(is_metal_water_interface)
            excluded |= frame[column].map(is_molecular_crystal)
    return frame.loc[~excluded].copy()


def load_system_metric_rows(path: Path, description: str) -> pd.DataFrame:
    """Read detailed overrides or the per-system cache beside a model summary."""
    def read_system_file(csv_path: Path) -> pd.DataFrame:
        frame = read_csv(csv_path, f"Per-system {description} CSV")
        if (description == "RDF" and csv_path.stem.startswith(RDF_SYSTEM_FILE_PREFIX)
                and not any(column in frame for column in ("calculator", "Calculator", "model", "mlip_model"))):
            frame["calculator"] = csv_path.stem.removeprefix(RDF_SYSTEM_FILE_PREFIX)
        return frame

    if path.is_file():
        frame = read_system_file(path)
        if any(column in frame for column in SYSTEM_ROW_COLUMNS):
            return frame
    directory = path if path.is_dir() else path.parent
    if description == "RDF":
        files = sorted(directory.glob(f"{RDF_SYSTEM_FILE_PREFIX}*.csv"))
        if files:
            return pd.concat([read_system_file(csv_path) for csv_path in files], ignore_index=True)
    else:
        detailed_path = directory / SYSTEM_METRIC_FILES[description]
        if detailed_path.is_file():
            return read_system_file(detailed_path)
    raise FileNotFoundError(
        f"System exclusion requires per-system {description} results in {directory}. "
        "Generate those metric results or supply a per-system CSV override."
    )


def standardize_rdf(df_rdf_raw: pd.DataFrame) -> pd.DataFrame:
    model_col = pick_first_column(
        df_rdf_raw,
        ["calculator", "Calculator", "model", "mlip_model"],
        "RDF model column",
    )
    error_col = next(
        (
            col
            for col in (
                "rdf_error_percent",
                "RDF_Error",
                "Mean RDF Error [%]",
                "RDF Error [%]",
                "rdf_error_mean",
            )
            if col in df_rdf_raw.columns
        ),
        None,
    )
    similarity_col = next(
        (
            col
            for col in (
                "rdf_similarity_percent",
                "Similarity_Score",
                "Mean Similarity Score [%]",
                "RDF Similarity [%]",
                "rdf_similarity_mean",
                "rdf_similarity",
            )
            if col in df_rdf_raw.columns
        ),
        None,
    )
    if error_col is None and similarity_col is None:
        raise ValueError("RDF table needs an RDF error or similarity column.")
    metric_col = error_col or similarity_col
    out = df_rdf_raw[[model_col, metric_col]].copy()
    out = out.rename(columns={model_col: "calculator"})
    out["calculator"] = (
        out["calculator"].astype(str).str.strip().map(normalize_model_name)
    )
    if error_col is not None:
        out["rdf_error_percent"] = metric_values_to_percent(out[metric_col], metric_col)
    else:
        similarity = metric_values_to_percent(out[metric_col], metric_col)
        out["rdf_error_percent"] = 100.0 - similarity
    return aggregate_system_metrics(out[["calculator", "rdf_error_percent"]], df_rdf_raw)


def standardize_vdos(df_vdos_raw: pd.DataFrame) -> pd.DataFrame:
    model_col = pick_first_column(
        df_vdos_raw,
        ["model", "mlip_model", "calculator", "Calculator"],
        "VDOS model column",
    )
    error_col = next(
        (
            col
            for col in (
                "vdos_error_percent",
                "VDOS Error [%]",
                "Mean VDOS Error [%]",
                "final_mean_vdos_error",
                "mean_vdos_error",
                "vdos_error",
            )
            if col in df_vdos_raw.columns
        ),
        None,
    )
    similarity_col = next(
        (
            col
            for col in (
                "vdos_similarity_percent",
                "Mean Similarity Score [%]",
                "VDOS Similarity [%]",
                "final_mean_vdos_similarity",
                "mean_vdos_similarity",
                "vdos_similarity",
            )
            if col in df_vdos_raw.columns
        ),
        None,
    )
    if error_col is None and similarity_col is None:
        raise ValueError("VDOS table needs a VDOS error or similarity column.")
    metric_col = error_col or similarity_col
    out = df_vdos_raw[[model_col, metric_col]].copy()
    out = out.rename(columns={model_col: "calculator"})
    out["calculator"] = (
        out["calculator"].astype(str).str.strip().map(normalize_model_name)
    )
    metric = metric_values_to_percent(out[metric_col], metric_col)
    out["vdos_error_percent"] = metric if error_col is not None else 100.0 - metric
    return aggregate_system_metrics(out[["calculator", "vdos_error_percent"]], df_vdos_raw)


def standardize_pressure(
    df_pressure_raw: pd.DataFrame,
    *,
    backend: str | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    df_pressure_raw = filter_pressure_systems(df_pressure_raw, include_molecular_crystals=True)
    for column, value in (("backend", backend), ("mode", mode)):
        if value is not None and column in df_pressure_raw.columns:
            df_pressure_raw = df_pressure_raw.loc[
                df_pressure_raw[column].astype(str).str.lower() == value.lower()
            ].copy()
    if df_pressure_raw.empty:
        raise ValueError(
            f"No pressure rows remain for backend={backend!r}, mode={mode!r}."
        )
    model_col = pick_first_column(
        df_pressure_raw,
        ["model", "calculator", "Calculator", "mlip_model"],
        "pressure model column",
    )
    error_col = next(
        (
            col
            for col in (
                "pressure_error_percent",
                "final_mean_pressure_error_percent",
                "mean_pressure_error_percent",
                "Pressure Error [%]",
            )
            if col in df_pressure_raw.columns
        ),
        None,
    )
    similarity_col = next(
        (
            col
            for col in (
                "pressure_similarity_percent",
                "final_mean_pressure_similarity_percent",
                "mean_pressure_similarity_percent",
                "Pressure Similarity [%]",
                "final_mean_pressure_similarity",
            )
            if col in df_pressure_raw.columns
        ),
        None,
    )
    if error_col is None and similarity_col is None:
        raise ValueError("Pressure table needs a pressure error or similarity column.")
    metric_col = error_col or similarity_col
    out = df_pressure_raw[[model_col, metric_col]].copy()
    out = out.rename(columns={model_col: "calculator"})
    out["calculator"] = (
        out["calculator"].astype(str).str.strip().map(normalize_model_name)
    )
    metric = metric_values_to_percent(out[metric_col], metric_col)
    out["pressure_error_percent"] = metric if error_col is not None else 100.0 - metric
    return aggregate_system_metrics(out[["calculator", "pressure_error_percent"]], df_pressure_raw)


def model_color(model: str, tier_colors: dict[str, tuple[float, float, float]]) -> str:
    model = normalize_model_name(model)
    if model in TIER_1_MODELS:
        return tier_colors["tier_1"]
    if model in TIER_2_MODELS:
        return tier_colors["tier_2"]
    if model in TIER_3_MODELS:
        return tier_colors["tier_3"]
    if model in TIER_4_MODELS:
        return tier_colors["tier_4"]
    return "#757575"


def standardize_force_rmse(df_means_raw: pd.DataFrame, *, per_system: bool = False) -> pd.DataFrame:
    means_model_col = pick_first_column(
        df_means_raw,
        ["calculator", "Calculator", "model", "mlip_model"],
        "means model column",
    )
    force_rmse_col = pick_first_column(
        df_means_raw,
        ["force_rmse", "force_RMSE", "mean_force_rmse"],
        "force RMSE column",
    )
    out = df_means_raw[[means_model_col, force_rmse_col]].copy()
    out = out.rename(
        columns={means_model_col: "calculator", force_rmse_col: "force_rmse"}
    )
    out["calculator"] = out["calculator"].map(normalize_model_name)
    out["force_rmse"] = pd.to_numeric(out["force_rmse"], errors="coerce")
    return aggregate_system_metrics(out, df_means_raw) if per_system else aggregate_models(out)


def force_rmse_excluding_systems(
    frame: pd.DataFrame, source: str | None = None, *,
    exclude_hydrogen: bool = False, exclude_pt_water: bool = False,
) -> pd.DataFrame:
    """Average successful per-system RMSEs after applying system exclusions."""
    if source is not None and "source" in frame:
        frame = frame.loc[frame["source"] == source].copy()
    model_column = pick_first_column(
        frame, ["calculator", "Calculator", "model", "mlip_model"], "RMSE model column",
    )
    # Keep models with only excluded RMSEs available in the F1/k_SRME panels.
    models = pd.DataFrame({
        "calculator": frame[model_column].map(normalize_model_name).drop_duplicates(),
    })
    frame = metric_rows_excluding_systems(
        frame, description="force RMSE", source=source,
        exclude_hydrogen=exclude_hydrogen, exclude_pt_water=exclude_pt_water,
    )
    if source is not None and "torchsim" in source:
        if "trajectory" not in frame:
            raise ValueError(
                "Per-system TorchSim force RMSE rows require a trajectory column "
                "to exclude failed MD runs."
            )
        succeeded = pd.Series([
            torchsim_md_succeeded(cohort_trajectory_path(
                CONFIG_DIR / "data", source, Path(trajectory).parent.name, model,
            )) if isinstance(trajectory, str) else False
            for trajectory, model in zip(frame["trajectory"], frame[model_column])
        ], index=frame.index, dtype=bool)
        frame = frame.loc[succeeded]
    means = standardize_force_rmse(frame)
    return models.merge(means, on="calculator", how="left")


def load_force_rmse(
    path: Path, *, exclude_hydrogen: bool = False, source: str | None = None,
    exclude_pt_water: bool = False,
    stable_filter: StableMDFilter | None = None,
) -> pd.DataFrame:
    """Load model means, or filter and average detailed per-system RMSE rows."""
    if path.is_file():
        frame = pd.read_csv(path)
    elif not path.is_dir():
        raise FileNotFoundError(f"Force-RMSE input not found: {path}")
    else:
        frames: list[pd.DataFrame] = []
        for csv_path in sorted(path.rglob("rmse-results-all_*.csv")):
            frame = pd.read_csv(csv_path)
            if "force_rmse" not in frame.columns:
                continue
            frame["calculator"] = csv_path.stem.removeprefix("rmse-results-all_")
            frames.append(frame)
        if not frames:
            raise FileNotFoundError(
                f"No rmse-results-all_*.csv files with force_rmse found under {path}"
            )
        frame = pd.concat(frames, ignore_index=True)
    if stable_filter is not None:
        model_column = pick_first_column(
            frame, ["calculator", "Calculator", "model", "mlip_model"], "RMSE model column",
        )
        if source is not None and "source" in frame:
            frame = frame.loc[frame["source"] == source].copy()
        models = pd.DataFrame({"calculator": frame[model_column].map(normalize_model_name).drop_duplicates()})
        frame = metric_rows_excluding_systems(
            frame, description="force RMSE", source=source,
            exclude_hydrogen=exclude_hydrogen, exclude_pt_water=exclude_pt_water,
        )
        frame = stable_filter.filter_rows(frame, "force RMSE")
        return models.merge(standardize_force_rmse(frame, per_system=True), on="calculator", how="left")
    if exclude_hydrogen or exclude_pt_water:
        return force_rmse_excluding_systems(
            frame, source, exclude_hydrogen=exclude_hydrogen, exclude_pt_water=exclude_pt_water,
        )
    return standardize_force_rmse(frame)


def standardize_score(
    frame: pd.DataFrame,
    *,
    value_candidates: list[str],
    output_column: str,
    description: str,
) -> pd.DataFrame:
    model_col = pick_first_column(
        frame,
        ["calculator", "Calculator", "model", "mlip_model"],
        f"{description} model column",
    )
    value_col = pick_first_column(frame, value_candidates, description)
    out = frame[[model_col, value_col]].rename(
        columns={model_col: "calculator", value_col: output_column}
    )
    out["calculator"] = out["calculator"].map(matbench_model_key)
    out[output_column] = pd.to_numeric(out[output_column], errors="coerce")
    distinct_values = out.groupby("calculator")[output_column].nunique()
    conflicting_models = distinct_values.index[distinct_values > 1].tolist()
    if conflicting_models:
        raise ValueError(
            f"Conflicting {description} values for Matbench model(s): "
            + ", ".join(conflicting_models)
        )
    return aggregate_models(out)


def read_csv(path: Path, description: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found: {path}. Supply its command-line override."
        )
    return pd.read_csv(path)


def load_joined_data(
    args: argparse.Namespace, *, stable_md_only: bool = True, md_data_dir: Path | None = None,
) -> pd.DataFrame:
    """Build the shared stable-MD metric inputs for Figure 6 and SI7-SI9."""
    default_force, default_rdf, default_vdos = source_paths(args.source)
    pressure_backend, pressure_mode = source_pressure_provenance(args.source)

    exclude_hydrogen = getattr(args, "exclude_hydrogen_force_rmse", False)
    exclude_pt_water = getattr(args, "exclude_pt_water", False)
    data_dir = md_data_dir or getattr(args, "md_data_dir", None) or CONFIG_DIR / "data"
    stable_filter = StableMDFilter(data_dir, args.source) if stable_md_only else None
    if exclude_hydrogen or exclude_pt_water or stable_md_only:
        default_force = default_force.with_name("rmse_per_system.csv")
    df_means = load_force_rmse(
        args.force_rmse_input or default_force,
        exclude_hydrogen=exclude_hydrogen,
        exclude_pt_water=exclude_pt_water,
        source=args.source,
        stable_filter=stable_filter,
    )
    df_f1 = standardize_score(
        read_csv(args.f1_file, "F1 score CSV"),
        value_candidates=["f1_score", "f1", "F1"],
        output_column="f1_score",
        description="F1 score column",
    )
    df_ksrme = standardize_score(
        read_csv(args.ksrme_file, "k_SRME score CSV"),
        value_candidates=[
            "ksrme_score",
            "k_srme_score",
            "k_SRME_score",
            "k_SRME",
            "κ_SRME",
        ],
        output_column="ksrme_score",
        description="k_SRME score column",
    )
    def read_metric_input(path: Path, description: str) -> pd.DataFrame:
        if exclude_hydrogen or exclude_pt_water or stable_md_only:
            frame = metric_rows_excluding_systems(
                load_system_metric_rows(path, description), description=description, source=args.source,
                exclude_hydrogen=exclude_hydrogen, exclude_pt_water=exclude_pt_water,
            )
            return stable_filter.filter_rows(frame, description) if stable_filter is not None else frame
        return read_csv(path, f"{description} metric CSV")

    df_rdf = standardize_rdf(read_metric_input(args.rdf_file or default_rdf, "RDF"))
    df_pressure = standardize_pressure(
        read_metric_input(
            args.pressure_file or CONFIG_DIR / "pressures/results" / args.source / "model_pressure_error_metric.csv",
            "pressure",
        ),
        backend=args.pressure_backend or pressure_backend,
        mode=args.pressure_mode or pressure_mode,
    )
    df_vdos = standardize_vdos(
        read_metric_input(
            args.vdos_model_means_file or default_vdos,
            "VDOS",
        )
    )

    joined = df_means.copy()
    joined["matbench_model"] = joined["calculator"].map(matbench_model_key)
    for scores in (df_f1, df_ksrme):
        joined = joined.merge(
            scores.rename(columns={"calculator": "matbench_model"}),
            on="matbench_model", how="left", validate="many_to_one",
        )
    joined = joined.drop(columns="matbench_model")
    joined = joined.merge(df_rdf, on="calculator", how="left")
    joined = joined.merge(df_pressure, on="calculator", how="left")
    joined = joined.merge(df_vdos, on="calculator", how="left")

    for col in [
        "force_rmse",
        "f1_score",
        "ksrme_score",
        "rdf_error_percent",
        "pressure_error_percent",
        "vdos_error_percent",
    ]:
        if col in joined.columns:
            joined[col] = pd.to_numeric(joined[col], errors="coerce")

    joined = filter_paper_models(joined, source=args.source, model_column="calculator")
    excluded_models_lower = {model.lower() for model in EXCLUDED_MODELS}
    joined = joined[
        ~joined["calculator"].str.lower().isin(excluded_models_lower)
    ].copy()
    if joined.empty:
        raise ValueError("No models left after exclusions.")

    empty_metrics = [
        col
        for col in (
            "force_rmse",
            "f1_score",
            "ksrme_score",
            "rdf_error_percent",
            "pressure_error_percent",
            "vdos_error_percent",
        )
        if col not in joined.columns or joined[col].notna().sum() == 0
    ]
    if empty_metrics:
        raise ValueError(
            "No model overlap produced finite values for: " + ", ".join(empty_metrics)
        )

    joined = joined.sort_values("calculator").reset_index(drop=True)
    return joined


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create separate 1x3 correlation panels for RDF error, pressure histogram error, and VDOS error "
            "against [Force RMSE, F1 score, k_SRME score]."
        )
    )
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default=DEFAULT_SOURCE,
        help="Trajectory source used to locate generated force, RDF, VDOS, and pressure metrics.",
    )
    parser.add_argument(
        "--force-rmse-input",
        "--means-file",
        dest="force_rmse_input",
        type=Path,
        default=None,
        help=(
            "Override the source-specific RMSE input with a per-system CSV or a "
            "directory of rmse-results-all_*.csv files. Stable-MD filtering "
            "requires per-system rows (default: rmse_per_system.csv)."
        ),
    )
    add_force_rmse_exclusion_option(parser)
    parser.add_argument(
        "--md-data-dir",
        type=Path,
        default=None,
        help="MD data root used to identify completed, stable runs (default: paper_v2_configs/data).",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Print stable-MD model averages used in the correlations without creating figures.",
    )
    parser.add_argument(
        "--rdf-file",
        type=Path,
        default=None,
        help="Override the RDF summary or per-system CSV (or per-model CSV directory).",
    )
    parser.add_argument(
        "--pressure-file",
        type=Path,
        default=None,
        help="Generated CSV with model-level or per-system pressure histogram metrics.",
    )
    parser.add_argument(
        "--pressure-backend",
        default=None,
        help="Pressure backend to select (default: inferred from --source).",
    )
    parser.add_argument(
        "--pressure-mode",
        default=None,
        help="Pressure mode to select (default: inferred from --source).",
    )
    parser.add_argument(
        "--vdos-model-means-file",
        type=Path,
        default=None,
        help="Override the source-specific VDOS summary or per-system CSV.",
    )
    parser.add_argument(
        "--f1-file",
        type=Path,
        default=DEFAULT_SCORE_DIR / "f1-scores.csv",
        help=(
            "CSV with model-level F1 scores. The repository-local default can be "
            "overridden when these external benchmark scores are stored elsewhere."
        ),
    )
    parser.add_argument(
        "--ksrme-file",
        type=Path,
        default=DEFAULT_SCORE_DIR / "ksrme-scores.csv",
        help=(
            "CSV with model-level k_SRME scores. The repository-local default can be "
            "overridden when these external benchmark scores are stored elsewhere."
        ),
    )
    parser.add_argument(
        "--rdf-output-file",
        type=Path,
        default=None,
        help="Output path for the RDF correlation plot.",
    )
    parser.add_argument(
        "--pressure-output-file",
        type=Path,
        default=None,
        help="Output path for the pressure histogram correlation plot.",
    )
    parser.add_argument(
        "--vdos-output-file",
        type=Path,
        default=None,
        help="Output path for the VDOS correlation plot.",
    )
    args = parser.parse_args(argv)
    for metric in ("rdf", "pressure", "vdos"):
        argument = f"{metric}_output_file"
        if getattr(args, argument) is None:
            setattr(args, argument, correlation_output_path(
                f"figure_SI_7_8_9_{metric}", args.exclude_hydrogen_force_rmse,
                args.exclude_pt_water,
            ))
    return args


def add_tier_legend(
    fig: plt.Figure, tier_colors: dict[str, tuple[float, float, float]]
) -> None:
    h1 = mlines.Line2D(
        [],
        [],
        color=tier_colors["tier_1"],
        marker="o",
        linestyle="None",
        markersize=8,
        label="Tier 1",
    )
    h2 = mlines.Line2D(
        [],
        [],
        color=tier_colors["tier_2"],
        marker="o",
        linestyle="None",
        markersize=8,
        label="Tier 2",
    )
    h3 = mlines.Line2D(
        [],
        [],
        color=tier_colors["tier_3"],
        marker="o",
        linestyle="None",
        markersize=8,
        label="Tier 3",
    )
    h4 = mlines.Line2D(
        [],
        [],
        color=tier_colors["tier_4"],
        marker="o",
        linestyle="None",
        markersize=8,
        label="Tier 4",
    )
    fig.legend(
        handles=[h1, h2, h3, h4],
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
    )


def position_dense_model_labels(fig: plt.Figure, axes: np.ndarray) -> None:
    """Resolve dense labels with deterministic restarts, keeping names near dots.

    The shared greedy placer can trap several labels at the same left edge.
    Search side and vertical offsets together, then retain the best bounded
    placement across several label orders. No connectors are introduced.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    padding = fig.dpi / 72
    rng = np.random.default_rng(0)

    def overlap(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
        if not len(others):
            return np.zeros((len(boxes), 0))
        lower = np.maximum(boxes[:, None, :2], others[None, :, :2])
        upper = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
        return np.prod(np.maximum(upper - lower, 0), axis=2)

    for ax in axes:
        labels = [t for t in ax.texts if getattr(t, "_model_point_label", False)]
        if not labels:
            continue
        boundary = ax.get_window_extent(renderer)
        fixed = np.array([
            t.get_window_extent(renderer).extents
            for t in ax.texts if t not in labels
        ]).reshape(-1, 4)
        marker_radius = 4 * padding
        markers = np.array([
            (x - marker_radius, y - marker_radius, x + marker_radius, y + marker_radius)
            for collection in ax.collections
            for x, y in collection.get_offset_transform().transform(collection.get_offsets())
        ]).reshape(-1, 4)
        positions, boxes, costs = [], [], []
        for text in labels:
            choices = [
                ((direction * dx, dy), horizontal,
                 "bottom" if dy > 0 else "top" if dy < 0 else "center")
                for direction, horizontal in ((1, "left"), (-1, "right"))
                for dx in (3, 6, 9, 12, 18, 24)
                for dy in range(-24, 25, 3)
            ]
            choices.extend(
                ((dx, dy), "center", "bottom" if dy > 0 else "top")
                for dx in range(-48, 49, 6)
                for dy in range(-24, 25, 3) if dy
            )
            accepted, accepted_boxes, distances = [], [], []
            point = ax.transData.transform(text.xy)
            for offset, horizontal, vertical in choices:
                text.set_position(offset)
                text.set_horizontalalignment(horizontal)
                text.set_verticalalignment(vertical)
                box = text.get_window_extent(renderer)
                gap = np.maximum(np.maximum(box.p0 - point, point - box.p1), 0)
                distance = np.linalg.norm(gap) * 72 / fig.dpi
                if (distance > 26 or box.x0 < boundary.x0 + padding
                        or box.x1 > boundary.x1 - padding
                        or box.y0 < boundary.y0 + padding
                        or box.y1 > boundary.y1 - padding):
                    continue
                accepted.append((offset, horizontal, vertical))
                accepted_boxes.append(box.extents + [-padding, -padding, padding, padding])
                distances.append(distance)
            if not accepted:
                raise ValueError(f"No nearby in-panel position for {text.get_text()}")
            positions.append(accepted)
            boxes.append(np.array(accepted_boxes))
            costs.append(overlap(boxes[-1], fixed).sum(axis=1) * 1000
                         + overlap(boxes[-1], markers).sum(axis=1) * 1000
                         + np.array(distances) * 0.01)

        best_indices, best_cost = None, float("inf")
        for restart in range(24):
            chosen = np.array([rng.integers(len(b)) for b in boxes])
            if restart == 0:
                chosen = np.array([np.argmin(c) for c in costs])
            for _ in range(30):
                changed = False
                for index in rng.permutation(len(labels)):
                    other_boxes = np.array([boxes[j][chosen[j]]
                                            for j in range(len(labels)) if j != index])
                    scores = costs[index] + 1000 * overlap(boxes[index], other_boxes).sum(axis=1)
                    candidate = int(np.argmin(scores))
                    changed |= chosen[index] != candidate
                    chosen[index] = candidate
                if not changed:
                    break
            placed = np.array([boxes[i][chosen[i]] for i in range(len(labels))])
            score = (sum(costs[i][chosen[i]] for i in range(len(labels)))
                     + 1000 * np.triu(overlap(placed, placed), 1).sum())
            if score < best_cost:
                best_indices, best_cost = chosen.copy(), score
            if best_cost < 100:
                break
        for text, choices, index in zip(labels, positions, best_indices):
            offset, horizontal, vertical = choices[index]
            text.set_position(offset)
            text.set_horizontalalignment(horizontal)
            text.set_verticalalignment(vertical)


def plot_single_error_figure(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    output_file: str | Path,
    tier_colors: dict[str, tuple[float, float, float]],
    exclude_hydrogen_force_rmse: bool = False,
    exclude_pt_water: bool = False,
    source: str | Path | None = None,
) -> None:
    x_metrics = [
        ("force_rmse", force_rmse_axis_label(exclude_hydrogen_force_rmse, exclude_pt_water)),
        ("f1_score", "F1 score"),
        ("ksrme_score", r"$\kappa_{\mathrm{SRME}}$ score"),
    ]
    y_label = error_axis_label(y_label, exclude_hydrogen_force_rmse, exclude_pt_water)

    fig, axes_arr = plt.subplots(
        1,
        3,
        figsize=SPLIT_FIGSIZE,
        sharey=True,
    )
    axes = np.asarray(axes_arr)

    for col_idx, (x_col, x_label) in enumerate(x_metrics):
        ax = axes[col_idx]
        ax.tick_params(axis="y", labelleft=col_idx == 0)
        ax.set_ylabel(y_label if col_idx == 0 else "")
        ax.set_xlabel(x_label)
        ax.text(
            0.02,
            0.95,
            f"({string.ascii_lowercase[col_idx]})",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=FONT_SIZE,
        )

        sub = df[["calculator", x_col, y_col]].dropna().copy()
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=FONT_SIZE)
            ax.grid()
            continue

        x = sub[x_col].to_numpy(dtype=float)
        y = sub[y_col].to_numpy(dtype=float)
        colors = [
            model_color(model, tier_colors) for model in sub["calculator"].to_numpy()
        ]

        ax.scatter(x, y, c=colors, edgecolor="k", linewidth=0.4, s=40)
        ax.margins(x=0.08, y=0.12)

        for xi, yi, model in zip(x, y, sub["calculator"].to_numpy()):
            xytext, horizontal_alignment, vertical_alignment = inward_label_offset(
                ax, xi
            )
            label = display_name(str(model), source)
            identity, separator, execution = label.rpartition(" (")
            if separator and len(label) > 28:
                label = f"{identity}\n({execution}"
            txt = ax.annotate(
                label,
                xy=(xi, yi),
                xytext=xytext,
                textcoords="offset points",
                fontsize=FONT_SIZE,
                alpha=0.8,
                ha=horizontal_alignment,
                va=vertical_alignment,
                annotation_clip=False,
                bbox={
                    "boxstyle": "round,pad=0.08",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.55,
                },
            )
            txt._model_point_label = True

        try:
            if np.nanstd(x) > 0.0:
                coef = np.polyfit(x, y, 1)
                x_line = np.linspace(np.nanmin(x), np.nanmax(x), 100)
                y_line = coef[0] * x_line + coef[1]
                ax.plot(x_line, y_line, color="gray", linestyle="--", linewidth=1)
        except Exception:
            pass

        try:
            if np.nanstd(x) > 0.0 and np.nanstd(y) > 0.0:
                r = np.corrcoef(x, y)[0, 1]
                ax.text(
                    0.98, 0.985,
                    f"r = {r:.2f}",
                    transform=ax.transAxes,
                    va="top", ha="right",
                    fontsize=FONT_SIZE,
                )
        except Exception:
            pass

        ax.grid()

    add_tier_legend(fig, tier_colors)
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Execution labels can extend beyond their initial axes. Fixed margins
    # prevent tight_layout from shrinking the three panels around those
    # temporary text positions before the bounded label search runs.
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.11, top=0.87, wspace=0.12)
    # Every metric can contain coincident UMA/PET/GRACE points. Use the same
    # deterministic bounded search for all three rows, rather than leaving
    # the pressure/VDOS rows with greedy labels trapped in a dense cluster.
    position_dense_model_labels(fig, axes.ravel())
    fig.savefig(output_path)
    print(f"Saved {output_path}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    df = load_joined_data(args)
    if args.data_only:
        print("Stable-MD model averages for SI7-SI9:")
        print(df.to_string(index=False))
        return

    tier_colors = {
        "tier_1": palette[2],
        "tier_2": palette[1],
        "tier_3": palette[3],
        "tier_4": palette[0],
    }

    plot_single_error_figure(
        df=df,
        y_col="rdf_error_percent",
        y_label="RDF error [%]",
        output_file=args.rdf_output_file,
        tier_colors=tier_colors,
        exclude_hydrogen_force_rmse=args.exclude_hydrogen_force_rmse,
        exclude_pt_water=args.exclude_pt_water,
        source=args.source,
    )
    plot_single_error_figure(
        df=df,
        y_col="pressure_error_percent",
        y_label="Pressure histogram error [%]",
        output_file=args.pressure_output_file,
        tier_colors=tier_colors,
        exclude_hydrogen_force_rmse=args.exclude_hydrogen_force_rmse,
        exclude_pt_water=args.exclude_pt_water,
        source=args.source,
    )
    plot_single_error_figure(
        df=df,
        y_col="vdos_error_percent",
        y_label="VDOS error [%]",
        output_file=args.vdos_output_file,
        tier_colors=tier_colors,
        exclude_hydrogen_force_rmse=args.exclude_hydrogen_force_rmse,
        exclude_pt_water=args.exclude_pt_water,
        source=args.source,
    )


if __name__ == "__main__":
    main()
