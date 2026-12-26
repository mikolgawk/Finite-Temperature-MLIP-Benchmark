"""Shared paths and table loaders for the Pareto/correlation figures."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CONFIG_DIR))
from system_filters import filter_pressure_systems
from model_display_names import normalize_display_key
from metric_sources import source_from_path
from paper_models import filter_paper_models

SOURCES = (
    "mlip-trajs-ase",
    "mlip-trajs-torchsim-eager",
    "mlip-trajs-ase-accelerated",
    "mlip-trajs-torchsim-accelerated",
)
DEFAULT_SOURCE = "mlip-trajs-torchsim-eager"
DEFAULT_VDOS_RESULTS_DIR = CONFIG_DIR / "vdos" / "results"
VDOS_MODEL_FILE = "vdos_model_mean_ev_normalized_same_simulation_length.csv"
# Presentation exclusions for SI18 only; underlying benchmark metrics are kept.
SI18_EXCLUDED_MODELS = {
    "mlip-trajs-ase-accelerated": {"uma-s-omat-turbo", "uma-m-omat-turbo"},
}

DEFAULT_PRESSURE_FILE = CONFIG_DIR / "pressures" / "results" / DEFAULT_SOURCE / "model_pressure_error_metric.csv"


def pressure_path(source: str) -> Path:
    return CONFIG_DIR / 'pressures' / 'results' / source / 'model_pressure_error_metric.csv'


def vdos_metrics_path(source: str, results_dir: Path | None = None) -> Path:
    """Choose refined VDOS by default; alternative roots require an override."""
    return (DEFAULT_VDOS_RESULTS_DIR if results_dir is None else results_dir) / source / VDOS_MODEL_FILE


def require_vdos_metrics_file(path: Path) -> None:
    """Reject missing chosen metrics instead of silently using older results."""
    if not path.is_file():
        source_option = f" --source {path.parent.name}" if path.parent.name in SOURCES else ""
        raise FileNotFoundError(
            f"VDOS metrics not found: {path}. Generate refined metrics with "
            "uv run --script paper_v2_configs/vdos/run_vdos_pipeline.py "
            f"--compute-only{source_option}, or explicitly select an existing "
            "VDOS input for a comparison. Legacy VDOS is never used as a fallback."
        )


def source_paths(source: str) -> tuple[Path, Path, Path]:
    """Return timing, RDF, and refined VDOS paths produced for *source*."""
    return (
        CONFIG_DIR / "data" / source,
        CONFIG_DIR / "rdfs" / "results" / source
        / "rdf_similarity_scores_same_simulation_length.csv",
        vdos_metrics_path(source),
    )


def source_pressure_provenance(source: str) -> tuple[str, str]:
    """Map a trajectory source to pressure metric backend and execution mode."""
    backend = "torchsim" if "torchsim" in source else "ase"
    mode = "md_accelerated" if source.endswith("-accelerated") else "md_eager"
    return backend, mode


def model_key(name: object) -> str:
    """Normalize execution-specific model names before joining metric tables."""
    key = str(name).strip().lower()
    key = key.replace("-force-only", "").replace("-stress", "")
    if key.endswith("-eager"):
        key = key.removesuffix("-eager")
    return normalize_display_key(key)


def values_to_percent(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if not finite.empty and float(finite.max()) <= 1.5:
        values = values * 100.0
    return values


def first_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    return next((column for column in candidates if column in df.columns), None)


def load_rdf(path: Path) -> pd.DataFrame:
    """Load a generated or legacy RDF model-summary table."""
    df = pd.read_csv(path)
    model_col = first_column(df, ("model", "Calculator", "calculator", "mlip_model"))
    error_col = first_column(
        df,
        ("rdf_error_percent", "Mean RDF Error [%]", "RDF Error [%]", "rdf_error_mean"),
    )
    similarity_col = first_column(
        df,
        (
            "rdf_similarity_percent",
            "Mean Similarity Score [%]",
            "RDF Similarity [%]",
            "rdf_similarity_mean",
        ),
    )
    if model_col is None or (error_col is None and similarity_col is None):
        raise ValueError(
            f"RDF file {path} needs a model column and an RDF error or similarity column."
        )

    out = pd.DataFrame({"model": df[model_col].map(model_key)})
    if error_col is not None:
        out["rdf_error_percent"] = values_to_percent(df[error_col])
        out["rdf_similarity_percent"] = 100.0 - out["rdf_error_percent"]
    else:
        out["rdf_similarity_percent"] = values_to_percent(df[similarity_col])
        out["rdf_error_percent"] = 100.0 - out["rdf_similarity_percent"]
    return filter_paper_models(
        out.groupby("model", as_index=False).mean(numeric_only=True), source_from_path(path)
    )


def load_vdos(path: Path) -> pd.DataFrame:
    """Load a generated or legacy VDOS model-summary table."""
    require_vdos_metrics_file(path)
    df = pd.read_csv(path)
    model_col = first_column(df, ("model", "mlip_model", "Calculator", "calculator"))
    error_col = first_column(
        df,
        (
            "vdos_error_percent",
            "Mean VDOS Error [%]",
            "VDOS Error [%]",
            "final_mean_vdos_error",
        ),
    )
    similarity_col = first_column(
        df,
        (
            "vdos_similarity_percent",
            "Mean Similarity Score [%]",
            "VDOS Similarity [%]",
            "final_mean_vdos_similarity",
        ),
    )
    if model_col is None or (error_col is None and similarity_col is None):
        raise ValueError(
            f"VDOS file {path} needs a model column and a VDOS error or similarity column."
        )

    out = pd.DataFrame({"model": df[model_col].map(model_key)})
    if error_col is not None:
        out["vdos_error_percent"] = values_to_percent(df[error_col])
        out["vdos_similarity_percent"] = 100.0 - out["vdos_error_percent"]
    else:
        out["vdos_similarity_percent"] = values_to_percent(df[similarity_col])
        out["vdos_error_percent"] = 100.0 - out["vdos_similarity_percent"]
    return filter_paper_models(
        out.groupby("model", as_index=False).mean(numeric_only=True), source_from_path(path)
    )


def load_si18_rdf_vdos_metrics(
    rdf_summary: Path, vdos_summary: Path, include_molecular_crystals: bool = False,
) -> pd.DataFrame:
    """Recompute each runner's SI18 errors without Pt/water, retaining penalties.

    Model summaries include Pt/water. The generated per-system scores are
    required here, even for failed runs that have no usable timing record.
    """
    require_vdos_metrics_file(vdos_summary)
    rdf = pd.read_csv(rdf_summary)
    calculator = first_column(rdf, ("Calculator", "model", "calculator"))
    if calculator is None:
        raise ValueError(f"No model column in {rdf_summary}")
    vdos_models = set(pd.read_csv(vdos_summary)["model"].map(model_key))
    pairs = vdos_summary.with_name("vdos_pair_errors_ev_normalized_same_simulation_length.csv")
    vdos = filter_pressure_systems(pd.read_csv(pairs), include_molecular_crystals)
    vdos["model"] = vdos["model"].map(model_key)
    rows = []
    for raw_model in rdf[calculator].unique():
        model = model_key(raw_model)
        if model not in vdos_models:
            continue
        details = rdf_summary.with_name(f"{rdf_summary.stem}_{raw_model}.csv")
        scores = filter_pressure_systems(pd.read_csv(details), include_molecular_crystals)
        r = scores.set_index("System")["RDF_Error"]
        v = vdos.loc[vdos.model.eq(model)].set_index("system")["vdos_error_percent"]
        if (r.empty or not r.index.is_unique or not v.index.is_unique
                or set(r.index) != set(v.index) or r.isna().any() or v.isna().any()):
            raise ValueError(f"SI18 needs matching per-system RDF and VDOS scores for {raw_model}")
        # The benchmark exports the mean RDF error to three decimal places.
        rows.append({
            "model": model,
            "RDF Error [%]": round(float(r.mean()), 3),
            "VDOS Error [%]": float(v.mean()),
        })
    if not rows:
        raise ValueError(f"No overlapping models between {rdf_summary} and {vdos_summary}")
    return pd.DataFrame(rows)


def load_pressure(
    path: Path,
    *,
    backend: str | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Load pressure errors, optionally selecting generated provenance columns."""
    df = filter_pressure_systems(pd.read_csv(path), include_molecular_crystals=True)
    for column, value in (("backend", backend), ("mode", mode)):
        if value is not None and column in df.columns:
            df = df.loc[df[column].astype(str).str.lower() == value.lower()].copy()
    if df.empty:
        raise ValueError(
            f"No pressure rows remain for backend={backend!r}, mode={mode!r} in {path}."
        )

    model_col = first_column(df, ("model", "mlip_model", "calculator"))
    error_col = first_column(
        df,
        (
            "final_mean_pressure_error_percent",
            "pressure_error_percent",
            "mean_pressure_error_percent",
            "Pressure Error [%]",
        ),
    )
    similarity_col = first_column(
        df,
        (
            "final_mean_pressure_similarity_percent",
            "pressure_similarity_percent",
            "mean_pressure_similarity_percent",
            "Pressure Similarity [%]",
            "final_mean_pressure_similarity",
        ),
    )
    if model_col is None or (error_col is None and similarity_col is None):
        raise ValueError(
            f"Pressure file {path} needs a model column and a pressure error or similarity column."
        )

    out = pd.DataFrame({"model": df[model_col].map(model_key)})
    if error_col is not None:
        out["pressure_error_percent"] = values_to_percent(df[error_col])
    else:
        out["pressure_error_percent"] = 100.0 - values_to_percent(df[similarity_col])
    return filter_paper_models(
        out.groupby("model", as_index=False).mean(numeric_only=True), source_from_path(path)
    )
