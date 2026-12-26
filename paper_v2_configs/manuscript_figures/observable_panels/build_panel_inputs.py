#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=1.26", "pandas>=2.2", "matplotlib>=3.9", "seaborn>=0.13", "scipy>=1.13"]
# ///
"""Extract manuscript panel inputs from the accelerated benchmark results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1]
# The standard pressure scripts import helpers alongside their entry points.
sys.path[:0] = [str(CONFIG), str(CONFIG / "pressures")]
from metric_sources import TORCHSIM_ACCELERATED as SOURCE, pressure_input_dir
from model_display_names import display_model_name
from rdfs import fig_3 as rdf
from vdos import figure_5 as vdos
from pressures import figure_4 as mae, figure_SI_6 as hist
import get_model_pressure_errors as pressure_metrics

BINS = 80
PT3CO = "bulkPt3Co_300K_J.Kioseoglou_VASP"
TIER_SIZES = [3, 2, 6, 6]
CLASSES = [group for group in rdf.SYSTEMS if rdf.include_system(group)]


def selections(best, worst):
    """A single disjoint pressure prediction can be the worst without a best."""
    if best is not None:
        yield "best", best
    if worst is not None and worst != best:
        yield "worst", worst


def save_inputs(path, panels, curves, *, overview=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    metadata = {"panels": panels}
    if overview is not None:
        metadata["tiers"] = overview
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(path.with_name("rdf_curves" if overview else path.name), **curves)


def build_rdf(root, out):
    directory = root / "rdfs" / "results" / SOURCE
    saved = directory / "rdf_same_simulation_length_saved"
    overall = rdf.load_overall_scores(directory / "rdf_similarity_scores_same_simulation_length.csv")
    scores = dict(zip(overall.Calculator.map(rdf.normalize_model_name), overall["RDF Error [%]"]))
    tiers = [[rdf.normalize_model_name(m) for m in models if rdf.normalize_model_name(m) in scores]
             for _, models, _ in rdf.TIER_DEFS]
    if list(map(len, tiers)) != TIER_SIZES or len(overall) != sum(TIER_SIZES):
        raise ValueError("Expected the 17 manuscript RDF models in four tiers.")
    expected = {s for group in CLASSES for s in rdf.SYSTEMS[group]}
    covered = set()
    for file in directory.glob("rdf_similarity_scores_same_simulation_length_*.csv"):
        model = rdf.normalize_model_name(file.stem.removeprefix("rdf_similarity_scores_same_simulation_length_"))
        if model in scores:
            covered.add(model)
            table = rdf.load_model_errors(file)
            if table is None or set(table.System) != expected or table.System.duplicated().any():
                raise ValueError(f"Expected one error per system, including failure penalties, in {file}")
    if covered != set(scores):
        raise ValueError(f"Missing per-system RDF tables for {set(scores) - covered}.")
    overview = [[dict(name=display_model_name(m, SOURCE), mean=scores[m]) for m in models]
                for models in tiers]

    def curve(system, model=None):
        data = rdf.load_saved_rdf(system, model, saved)
        if data is None:
            raise FileNotFoundError(f"Missing RDF for {system}, {model or 'reference'} in {saved}")
        return np.asarray(data)

    panels, curves = [], {}
    for group in CLASSES:
        key = chr(98 + len(panels))
        systems = rdf.SYSTEMS[group]
        system = rdf.select_system_with_worst_mean_rdf_error(systems, directory, saved)
        means = rdf.find_model_error_means(systems, directory)
        errors = rdf.find_model_system_errors(system, directory)
        curves[key] = curve(system)
        rows = []
        for i, models in enumerate(tiers):
            lines = []
            selected = rdf.pick_best_worst_models(system, models, errors, saved)
            for j, (_, model) in enumerate(selections(*selected)):
                name = f"{key}{i}{j}"
                curves[name] = curve(system, model)
                lines.append(dict(model=display_model_name(model, SOURCE), error=errors[model], key=name))
            rows.append(dict(mean=rdf.tier_mean_rdf_error(models, means), lines=lines))
        panels.append(dict(group=group, system=system, key=key, tiers=rows))
    save_inputs(out / "rdf" / "rdf_scores", panels, curves, overview=overview)

    # S4 uses all Pt3Co scores rather than the class averages in Fig. 3.
    errors = rdf.find_model_system_errors(PT3CO, directory)
    curves = {"ref": curve(PT3CO)}
    with (out / "pt3co_rdf_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tier", "model", "error_pct"])
        for i, models in enumerate(tiers, 1):
            ordered = sorted(models, key=lambda m: (errors[m], display_model_name(m, SOURCE)))
            for model in ordered:
                if not rdf.display_error_percent(errors[model]):
                    raise ValueError(f"S4 needs an eligible Pt3Co RDF for {model}.")
                writer.writerow([i, display_model_name(model, SOURCE), errors[model]])
            curves[f"t{i}_best"] = curve(PT3CO, ordered[0])
            curves[f"t{i}_worst"] = curve(PT3CO, ordered[-1])
    np.savez_compressed(out / "pt3co_rdf.npz", **curves)


def system_label(module, system):
    # Use the single-digit mathtext syntax of the manuscript panels.
    return module.format_system_name(system).replace("_{2}", "_2").replace("_{3}", "_3")


def build_vdos(root, out):
    directory = root / "vdos" / "results" / SOURCE
    pairs = vdos.load_normalized_pairs(
        directory / "vdos_pair_errors_ev_normalized_same_simulation_length.csv", source=SOURCE
    )

    expected = {s for group in CLASSES for s in rdf.SYSTEMS[group]}
    coverage = pairs.groupby("mlip_model").system.agg(set)
    if (len(coverage) != sum(TIER_SIZES) or any(s != expected for s in coverage)
            or pairs.duplicated(["system", "mlip_model"]).any()):
        raise ValueError("Expected one VDOS error per model and system, including failure penalties.")

    def local_path(filename):
        # The pair table records absolute paths on the machine that ran the MD.
        path = Path(filename)
        if SOURCE in path.parts:
            path = Path(*path.parts[path.parts.index(SOURCE) + 1:])
        return str(directory / path) if filename else ""

    def spectrum(filename):
        x, y = vdos.load_vdos(Path(filename))
        return np.array([x, vdos.normalize_area(x, y)])

    for column in ["ref_file", "mlip_file"]:
        pairs[column] = pairs[column].map(local_path)
    panels, curves = [], {}
    for group in CLASSES:
        key = chr(98 + len(panels))
        category = pairs[pairs.system_type == group]
        if category.empty:
            raise ValueError(f"Missing VDOS pairs for {group}")
        means = vdos.model_mean_vdos_error_by_category(category)
        system = vdos.select_system_with_worst_mean_vdos_error(category, group)
        selected = category[category.system == system]
        ref = vdos.pick_reference_row(selected, system)
        if ref is None:
            raise FileNotFoundError(f"Missing reference spectrum for {system} under {directory}")
        curves[key] = spectrum(ref.ref_file)
        rows = []
        for tier, (_, models, _) in enumerate(vdos.TIER_PANELS, 1):
            lines = []
            for role, model in selections(*vdos.pick_best_worst_models_for_tier(selected, models)):
                row = vdos.pick_model_row(selected, system, model, role == "best")
                name = f"{key}{tier}_{role}"
                curves[name] = spectrum(row.mlip_file)
                lines.append(dict(model=display_model_name(model, SOURCE),
                                  error=row.vdos_error_percent, key=name, role=role))
            rows.append(dict(mean=vdos.tier_mean_vdos_error(models, means), lines=lines))
        xmax = vdos.DEFAULT_XLIM_BY_SYSTEM_TYPE[group][1]
        peak = max(y[x <= xmax].max() for name, (x, y) in curves.items() if name.startswith(key))
        panels.append(dict(key=key, material=group, system=system_label(vdos, system),
                           tiers=rows, xmax=xmax, ymax=1.1 * peak))
    save_inputs(out / "vdos" / "vdos", panels, curves)


def pressure_panel(key, panel, *, use_mae):
    group, system, refs, values, errors, _ = panel
    if use_mae:
        visible = mae.visible_pressure_models(refs, values, BINS)
        tiers = [mae.choose_best_worst_from_scores(models, errors, visible)
                 for _, models, _ in mae.TIER_DEFS]
        plotted = {m for best, worst, _ in tiers for m in (best, worst) if m}
        windows = mae.distribution_axis_windows(
            [*refs.values(), *(values[m] for m in plotted)], list(refs.values())
        )
        if len(windows) != 1:
            raise ValueError(f"Expected a single 80-bin range for {system}, got {windows}")

        def histogram(data):
            return mae.histogram_segments(data, windows, BINS)[0]

        module, number, label = mae, mae.format_mae_value, mae.format_mae_value
    else:
        tiers = [hist.choose_best_worst(models, errors) for _, models, _ in hist.TIER_DEFS]
        visible = [m for m in values if hist.display_error_percent(errors.get(m, np.nan))]
        edges = hist.make_bin_edges(next(iter(refs.values())),
                                    [a for m in visible for a in (refs[m], values[m])], BINS)

        def histogram(data):
            return np.histogram(data, bins=edges, density=True)

        module, number, label = hist, hist.format_error_value, hist.format_subplot_error_percent

    def step_curve(data):
        density, edges = histogram(data)
        return np.array([np.repeat(edges, 2), np.r_[0., np.repeat(density, 2), 0.]])

    # Use the complete matched reference for the shared trace. A tier with no
    # successful runs can have a shorter reference (hydrogen in S7).
    curves = {key: step_curve(refs[next(iter(values))])}
    rows = []
    for tier, (best, worst, scores) in enumerate(tiers, 1):
        models = module.TIER_DEFS[tier - 1][1]
        reference = best or worst or next((m for m in models if m in refs), next(iter(refs)))
        ref = step_curve(refs[reference])
        ref_key = key
        if not np.array_equal(ref, curves[key]):
            ref_key = f"{key}{tier}_ref"
            curves[ref_key] = ref
        lines = []
        for role, model in selections(best, worst):
            if not np.array_equal(step_curve(refs[model]), ref):
                raise ValueError(f"Cannot share a reference between selected models on {system}")
            name = f"{key}{tier}_{role}"
            curves[name] = step_curve(values[model])
            lines.append(dict(model=display_model_name(model, SOURCE), error=scores[model],
                              error_label=label(scores[model]), key=name, role=role, model_id=model))
        mean = module.mean_finite(scores.values())
        rows.append(dict(reference=ref_key, mean=mean if np.isfinite(mean) else None,
                         mean_label=number(mean), n_valid=sum(m in values for m in models), lines=lines))
    return dict(key=key, material=group, system=system_label(module, system),
                system_id=system, tiers=rows), curves


def build_pressure(root, out):
    directory = root / "pressures" / "results"
    per_frame = pressure_input_dir(directory, SOURCE)
    ranking = pd.read_csv(directory / SOURCE / "model_pressure_error_metric.csv")
    models = hist.extract_overall_errors(ranking, SOURCE).model.drop_duplicates().tolist()
    if len(models) != sum(TIER_SIZES):
        raise ValueError("Expected pressure estimates for all 17 manuscript models.")
    # The topic scripts check completion against the matching HDF5 and timing files.
    previous = pressure_metrics.DEFAULT_MD_DATA_DIR
    try:
        pressure_metrics.DEFAULT_MD_DATA_DIR = root / "data"
        main = mae.collect_histogram_panels(per_frame, None, BINS)
        supplement = hist.collect_histogram_panels(per_frame, None, BINS, models)
    finally:
        pressure_metrics.DEFAULT_MD_DATA_DIR = previous

    for name, data in [("pressure_4", main), ("pressure_si", supplement)]:
        if [d[0] for d in data] != [g for g in CLASSES if g != "Metal-water interfaces"]:
            raise ValueError(f"Missing or out-of-order pressure panels for {name}.")
        panels, curves = [], {}
        for i, panel in enumerate(data):
            row, arrays = pressure_panel(chr(98 + i), panel, use_mae=name == "pressure_4")
            panels.append(row)
            curves.update(arrays)
        save_inputs(out / "pressure" / name, panels, curves)


def check_values(actual, expected, path):
    """Compare metadata exactly except for roundoff in floating-point scores."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different fields in {path}")
        for k in expected:
            check_values(actual[k], expected[k], f"{path}.{k}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different lengths in {path}")
        for i, item in enumerate(expected):
            check_values(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11, err_msg=path)
    elif actual != expected:
        raise ValueError(f"{path} differs: {actual!r} vs {expected!r}")


def check_inputs(out, expected, section):
    files = {
        "rdf": ("rdf/rdf_scores.json", "rdf/rdf_curves.npz", "pt3co_rdf_errors.csv", "pt3co_rdf.npz"),
        "pressure": ("pressure/pressure_4.json", "pressure/pressure_4.npz",
                     "pressure/pressure_si.json", "pressure/pressure_si.npz"),
        "vdos": ("vdos/vdos.json", "vdos/vdos.npz"),
    }
    for name in files[section]:
        path, reference = out / name, expected / name
        if path.suffix == ".csv":
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(reference),
                                          atol=1e-11, rtol=1e-10)
        elif path.suffix == ".json":
            check_values(json.loads(path.read_text()), json.loads(reference.read_text()), str(path))
        else:
            with np.load(path) as actual, np.load(reference) as target:
                if actual.keys() != target.keys():
                    raise ValueError(f"Different curve keys in {path}")
                for key in target:
                    np.testing.assert_allclose(actual[key], target[key], rtol=1e-10, atol=1e-11,
                                               err_msg=f"{path}: {key}")


def main():
    builders = {"rdf": build_rdf, "vdos": build_vdos, "pressure": build_pressure}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CONFIG,
                        help="The paper_v2_configs directory containing the benchmark results.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Empty staging directory.")
    parser.add_argument("--metric", choices=builders, action="append", help="Repeat to select a subset.")
    parser.add_argument("--check", action="store_true", help="Compare against the manuscript extracts.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Choose an empty output directory, {out} already contains files.")
    for name in dict.fromkeys(args.metric or builders):
        builders[name](args.root.resolve(), out)
        print(f"Extracted {name} panels into {out}")
        if args.check:
            check_inputs(out, HERE / "source", name)
            print(f"Verified {name} against the manuscript inputs")


if __name__ == "__main__":
    main()
