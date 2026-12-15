"""Authoritative model names used by every paper-v2 plot.

Edit ``MODEL_DISPLAY_NAMES`` to change a label everywhere. Keys are normalized
model identifiers (lowercase, without ``-force-only``, ``-stress``, or final
``-ase`` and ``-eager`` tags). Accelerated execution variants have their own
entries. Keep this mapping independent of execution labels: analysis code also
uses it to group models. Use ``display_model_name(name, source)`` for plot text.
"""

from __future__ import annotations


MODEL_DISPLAY_NAMES: dict[str, str] = {
    # Tier 1
    "chgnet": "CHGNet",
    "mace-mp-0": "MACE-MP-0",
    "mace-mp-0-compile": "MACE-MP-0",
    "grace-mp": "GRACE-2L-MPtrj",
    # Tier 2
    "mace-mpa-0": "MACE-MPA-0",
    "mace-mpa-0-compile": "MACE-MPA-0",
    "orb-v2": "orb-v2",
    # Tier 3: OAM models, MatterSim, and EquiformerV2.
    "mattersim-v1-5m": "MatterSim-v1.0.0-5M",
    "mattersim-v1-5m-compile": "MatterSim-v1.0.0-5M",
    "grace-oam": "GRACE-2L-OAM-L",
    "grace-oam-compiled": "GRACE-2L-OAM-L",
    "esen-30m-oam": "eSEN-30M-OAM",
    "nequip": "NequIP-OAM-L",
    "eq-v2-m-omat": "EquiformerV2",
    "pet-oam-xl": "PET-OAM-XL",
    "pet-oam-xl-torchscript": "PET-OAM-XL",
    # Tier 4
    "orb-v3-omat": "orb-v3-conservative-inf-omat",
    "orb-v3-direct-omat": "orb-v3-direct-20-omat",
    "pet-omat-xl": "PET-OMAT-XL",
    "pet-omat-xl-torchscript": "PET-OMAT-XL",
    "mace-mh-omat": "MACE-MH-1-OMAT",
    "mace-mh-omat-compile": "MACE-MH-1-OMAT",
    "uma-s-omat": "UMA-S-P1",
    "uma-s-omat-compile": "UMA-S-P1 (compile)",
    "uma-s-omat-turbo": "UMA-S-P1 (turbo)",
    "uma-m-omat": "UMA-M-P1",
    "uma-m-omat-compile": "UMA-M-P1 (compile)",
    "uma-m-omat-turbo": "UMA-M-P1 (turbo)",
}


MODEL_KEY_ALIASES = {
    "nequip-oam-l": "nequip",
    "chgnet-ase": "chgnet",
}


def normalize_display_key(name: object) -> str:
    """Normalize only tags that do not identify a distinct plotted variant."""
    key = str(name).strip().lower()
    key = key.replace("-force-only", "").replace("-stress", "")
    key = key.removesuffix("-ase")
    if key.endswith("-eager"):
        key = key.removesuffix("-eager")
    return MODEL_KEY_ALIASES.get(key, key)


def model_execution_label(name: object, source: object | None = None) -> str | None:
    """Describe the actual execution setting without changing model identity.

    Sources may be cohort names or input paths. The accelerated TorchSim
    cohort deliberately includes eager eSEN/EQ and ASE-eager CHGNet runs.
    ``compile`` covers torch.compile, AOTInductor, TorchScript and XLA.
    Explicit execution variants remain distinguishable even without a source.
    """
    key = normalize_display_key(name)
    if key not in MODEL_DISPLAY_NAMES:
        return None
    if key == "chgnet":
        return "ASE eager"
    if key in {"esen-30m-oam", "eq-v2-m-omat"}:
        return "eager"
    if key.endswith(("-compile", "-compiled", "-torchscript", "-turbo")) or key == "grace-mp":
        return "compile"
    if source is None:
        return None

    # Local import avoids a cycle: metric_sources normalizes model identifiers
    # with this module before resolving the physical trajectory provenance.
    from pathlib import Path
    from metric_sources import model_trajectory_source, source_from_path

    resolved_source = source_from_path(Path(str(source)))
    if resolved_source is None:
        return None
    physical_source = model_trajectory_source(resolved_source, key)
    if not physical_source.endswith("-accelerated"):
        return "eager"
    return "compile"


def display_model_name(name: object, source: object | None = None) -> str:
    """Mark only uncompiled execution; compiled configurations use plain names."""
    text = str(name).strip()
    key = normalize_display_key(text)
    label = MODEL_DISPLAY_NAMES.get(key, text)
    # Turbo is the paper's default accelerated UMA configuration. Keep its
    # raw identity distinct in MODEL_DISPLAY_NAMES and all metric joins.
    if key.endswith("-turbo"):
        label = label.removesuffix(" (turbo)")
    execution = model_execution_label(name, source)
    if execution == "compile":
        return label.removesuffix(" (compile)")
    if execution is None or label.endswith(f" ({execution})"):
        return label
    return f"{label} ({execution})"
