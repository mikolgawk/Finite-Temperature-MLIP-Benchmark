"""Export Fig. 7 and S14–S17 input tables from a V2 benchmark results tree."""

from __future__ import annotations

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

CONFIG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CONFIG))
from md_success import registered_md_failure_reason
from metric_sources import TORCHSIM_ACCELERATED as SOURCE, cohort_timing_files
from model_display_names import display_model_name, normalize_display_key as model_key
from system_filters import include_pressure_system, include_system

# Keep the submission cohort fixed even when new models are evaluated.
TIERS = {
    1: ("chgnet", "grace-mp", "mace-mp-0-compile"),
    2: ("mace-mpa-0-compile", "orb-v2"),
    3: ("grace-oam-compiled", "mattersim-v1-5m-compile", "nequip", "pet-oam-xl-torchscript",
        "esen-30m-oam", "eq-v2-m-omat"),
    4: ("mace-mh-omat-compile", "orb-v3-direct-omat", "orb-v3-omat", "pet-omat-xl-torchscript",
        "uma-m-omat-turbo", "uma-s-omat-turbo"),
}
MODELS = {model: tier for tier, models in TIERS.items() for model in models}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def unique(table, key, value):
    if key in table:
        raise ValueError(f"Duplicate entry for {key}")
    table[key] = value


def percent(value):
    value = float(value)
    if not 0 <= value <= 100:
        raise ValueError(f"Invalid error percentage: {value}")
    return value


def load_errors(root):
    def directory(topic):
        return root / topic / "results" / SOURCE

    rdf, vdos, pressure = {}, {}, {}
    prefix = "rdf_similarity_scores_same_simulation_length_"
    for file in sorted(directory("rdfs").glob(prefix + "*.csv")):
        model = model_key(file.stem.removeprefix(prefix))
        if model in MODELS:
            for row in read_csv(file):
                if include_system(row["System"]):
                    unique(rdf, (model, row["System"]), percent(row["RDF_Error"]))
    for row in read_csv(directory("vdos") / "vdos_pair_errors_ev_normalized_same_simulation_length.csv"):
        model = model_key(row["model"])
        if model in MODELS and include_system(row["system"]):
            unique(vdos, (model, row["system"]), percent(row["vdos_error_percent"]))
    for row in read_csv(directory("pressures") / "model_pressure_error_metric.csv"):
        model = model_key(row["model"])
        if model in MODELS:
            unique(pressure, model, percent(row["final_mean_pressure_error_percent"]))
    return rdf, vdos, pressure


def load_timings(root):
    # The RMSE aggregation has already checked MD completion, the matching
    # trajectory and audited failures. This lets an archive omit the large HDF5s.
    atoms, eligible, timings = {}, set(), {}
    for row in read_csv(root / "e_f_rmses" / "results" / SOURCE / "rmse_per_system.csv"):
        system = Path(row["trajectory"]).parent.name
        model = model_key(row["calculator"])
        if model not in MODELS or not include_system(system):
            continue
        n = int(row["natoms"])
        if n <= 0 or atoms.setdefault(system, n) != n:
            raise ValueError(f"Inconsistent atom count for {system}")
        eligible.add((model, system))
    for file in cohort_timing_files(root / "data" / SOURCE):
        model = model_key(file.stem.removeprefix("md_timing_"))
        system = file.parent.name
        key = (model, system)
        if key not in eligible:
            continue
        if registered_md_failure_reason(file):
            raise ValueError(f"Audited failure included in RMSE table: {file}")
        rows = list(read_csv(file))
        if not rows:
            continue
        row, = rows
        seconds = float(row["seconds_per_step"])
        if (row["system"] != system or model_key(row["calculator"]) != model
                or int(row["n_steps"]) <= 0 or not isfinite(seconds) or seconds <= 0):
            raise ValueError(f"Invalid timing in {file}")
        unique(timings, key, seconds)
    if timings.keys() != eligible:
        raise ValueError(f"Missing timing records for {sorted(eligible - timings.keys())}")
    return atoms, timings


def aggregate(model, pairs, pressure):
    base = {k: pairs[0][k] for k in ("model", "label", "tier")}
    rdf = round(mean(p["rdf_error_pct"] for p in pairs), 3)
    vdos = mean(p["vdos_error_pct"] for p in pairs)
    components = [rdf, vdos, pressure]
    base.update(rdf=rdf, vdos=vdos, pressure=pressure, combined=mean(components),
                lehmer=sum(x*x for x in components) / sum(components) if any(components) else 0.)
    timed = [p for p in pairs if p["seconds_per_step"] != ""]
    for name, subset in (("all", timed), ("pressure", [p for p in timed if include_pressure_system(p["system"])])):
        if not subset:
            raise ValueError(f"No eligible {name} timings for {model}")
        base[name + "_n"] = len(subset)
        base[name + "_ms"] = 1e3 * mean(p["seconds_per_step"] for p in subset)
        base[name + "_us_atom"] = mean(p["us_per_step_per_atom"] for p in subset)
    return base


def build(root):
    rdf, vdos, pressure = load_errors(root)
    atoms, times = load_timings(root)
    expected = {(m, s) for m in MODELS for s in atoms}
    if len(atoms) != 14 or rdf.keys() != expected or vdos.keys() != expected or pressure.keys() != MODELS.keys():
        raise ValueError("Expected all 17 submission models and 14 systems, including the failure penalties")
    observations, summaries = [], []
    for model, tier in MODELS.items():
        pairs = []
        for system, n in sorted(atoms.items()):
            key = (model, system)
            seconds = times.get(key)
            if seconds is None and (rdf[key] != 100 or vdos[key] != 100):
                raise ValueError(f"Missing eligible RMSE/timing row for {key} or missing failure penalty")
            pairs.append(dict(model=model, label=display_model_name(model, SOURCE), tier=tier,
                              system=system, natoms=n, seconds_per_step=seconds or "",
                              us_per_step_per_atom=1e6 * seconds / n if seconds else "",
                              rdf_error_pct=rdf[key], vdos_error_pct=vdos[key]))
        observations.extend(pairs)
        summaries.append(aggregate(model, pairs, pressure[model]))
    return {"timings_and_errors.csv": observations, "model_metrics.csv": summaries}


def export(root, output):
    tables = build(root)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {output / name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=CONFIG, help="Directory containing V2 data and results")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    export(args.root, args.output_dir)
