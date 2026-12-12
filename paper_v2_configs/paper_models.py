"""Model configurations selected for the paper, without changing run identity.

The accelerated benchmark uses the UMA turbo presets exclusively. Original
eager UMA runs remain available for eager comparisons; raw data for every
configuration is retained on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from metric_sources import source_from_path
from model_display_names import normalize_display_key

if TYPE_CHECKING:
    import pandas as pd


UMA_COMPILE_MODELS = frozenset({"uma-s-omat-compile", "uma-m-omat-compile"})
UMA_BASE_MODELS = frozenset({"uma-s-omat", "uma-m-omat"})


def _accelerated_source(source: object | None) -> bool | None:
    if source is None:
        return None
    resolved = source_from_path(Path(str(source)))
    if resolved is not None:
        return resolved.endswith("-accelerated")
    if "md_accelerated" in str(source) or "md-accelerated" in str(source):
        return True
    if "md_eager" in str(source) or "md-eager" in str(source):
        return False
    return None


def include_paper_model(model: object, source: object | None = None) -> bool:
    """Select UMA turbo over ordinary compilation in accelerated cohorts."""
    key = normalize_display_key(model)
    if key in UMA_COMPILE_MODELS:
        return False
    if key not in UMA_BASE_MODELS or source is None:
        return True
    return _accelerated_source(source) is not True


def filter_paper_models(
    frame: pd.DataFrame,
    source: object | None = None,
    model_column: str = "model",
) -> pd.DataFrame:
    """Filter a plotting/summary table while preserving its model IDs and data.

    A recognized explicit source takes precedence; mixed-source tables and
    copied input paths otherwise use their cohort ``source`` column, followed
    by physical ``trajectory_source``.
    """
    if frame.empty:
        return frame.copy()
    if _accelerated_source(source) is None:
        source_column = next(
            (column for column in ("source", "trajectory_source") if column in frame),
            None,
        )
        if source_column is not None:
            selected = [
                include_paper_model(model, row_source)
                for model, row_source in zip(frame[model_column], frame[source_column])
            ]
            return frame.loc[selected].copy()
    return frame.loc[frame[model_column].map(
        lambda model: include_paper_model(model, source)
    )].copy()
