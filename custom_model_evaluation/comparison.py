"""Compare saved runs to the archived V2 cohort on matched systems."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from time import time_ns

from paper_v2_configs.system_filters import is_metal_water_interface

from .comparison_plots import frontier_rows, pareto_indices, render_plots
from .md_eager._ase_runner import DEFAULT_METADATA
from .workflow import SCORES, _write_csv


SOURCE = DEFAULT_METADATA.parents[2] / "manuscript_figures/pareto_per_atom/source"
RDF, VDOS = "rdf_error_pct", "vdos_error_pct"
PRESSURE, COMBINED = "pressure_error_pct", "combined_error_pct"
COST = "us_per_step_per_atom"
LABELS = {RDF: "RDF", VDOS: "VDOS", PRESSURE: "Pressure", COMBINED: "Combined"}
REPORT_MARKER = "<!doctype html><!-- Dyna-Mat saved runs -->"


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _number(row, key):
    if row.get(key) in (None, ""):
        return None
    value = float(row[key])
    if (not math.isfinite(value) or value < 0 or (key == COST and not value)
            or (key.endswith("_pct") and value > 100)):
        raise ValueError(f"Invalid {key} in comparison data")
    return value


def _paper():
    models = _read(SOURCE / "model_metrics.csv")
    pairs = _read(SOURCE / "timings_and_errors.csv")
    systems = {}
    by_model = {}
    for row in pairs:
        name, n = row["system"], int(row["natoms"])
        if systems.setdefault(name, n) != n:
            raise ValueError(f"Inconsistent atom count for {name}")
        by_model.setdefault(row["model"], {})[name] = row
    if (len(models) != 17 or len(systems) != 14 or len(pairs) != 238
            or len({m["model"] for m in models}) != 17
            or any(by_model[m["model"]].keys() != systems.keys() for m in models)):
        raise ValueError("Expected the archived 17 models × 14 systems")
    return models, systems, by_model


def _mismatch(row, settings, standard, natoms):
    """Explain protocol differences without requiring the original reference paths."""
    fields = ("timestep", "temperature", "n_frames", "trajectory_length_ps", "thermostat_type",
              "thermostat_coupling_constant", "position_print_stride", "stress_print_stride",
              "vdos_contiguous_prefix_frames", "masses_u")
    wrong = [k for k in fields if settings.get(k) != standard.get(k)]
    steps = round(1000 * standard["trajectory_length_ps"] / standard["timestep"])
    # Failed trajectories and static-only evaluations may have no MD record.
    for key, expected in (("natoms", natoms), ("n_steps", steps)):
        if (row.get(key) or row[COST] is not None) and int(row.get(key) or 0) != expected:
            wrong.append(key)
    if row.get("n_frames") and int(row["n_frames"]) != steps // standard.get("position_print_stride", 1) + 1:
        wrong.append("saved frames")
    return ", ".join(wrong)


def _rank(value, references):
    if value is None or not references:
        return None
    return 1 + sum(x < value - 1e-12 for x in references)


def _load_run(root):
    config = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if config["quick"]:
        raise ValueError("Quick tests have no benchmark scores to compare.")
    results = _read(root / "per_system_metrics.csv")
    local = {r["system"]: r for r in results}
    if (not results or len(local) != len(results) or local.keys() != config["systems"].keys()
            or any(r["model"] != config["model"] or r["backend"] != config["backend"]
                   or r["mode"] != ("accelerated" if config["accelerated"] else "eager")
                   or r["quick"].lower() != "false" for r in results)):
        raise ValueError("Results do not match the full run manifest. Resume the run before comparing.")
    for system, row in local.items():
        if row["status"] not in ("ok", "error", "failed_md", "unstable"):
            raise ValueError(f"Unexpected status for {system}.")
        for key in SCORES:
            row[key] = _number(row, key)
        if row["status"] in ("failed_md", "unstable"):
            if row[COST] is not None or any(row[k] not in (None, 100.) for k in (RDF, VDOS, PRESSURE)):
                raise ValueError(f"Inconsistent MD penalty or timing for {system}.")
    return config, local


def _exclusions(runs, sizes, catalog):
    """A system enters every mean or none. A missing score never shrinks the cohort."""
    reasons = {}
    for system in dict.fromkeys(s for _, local in runs for s in local):
        if system not in sizes:
            reasons[system] = "Outside the 14 paper systems"
            continue
        issues = []
        for config, local in runs:
            prefix = config["run_id"] + " " if len(runs) > 1 else ""
            if system not in local:
                issues.append(prefix + "missing system")
                continue
            settings = config["systems"][system]["metadata"]
            wrong = _mismatch(local[system], settings, catalog[system], sizes[system])
            if wrong:
                issues.append(prefix + "differs from paper in " + wrong)
        # Compare like digests only. Public conversions and original XYZ files differ.
        for key in ("public_sha256", "reference_sha256", "vdos_reference_sha256"):
            digests = {config["systems"][system]["metadata"].get(key)
                       for config, local in runs if system in local}
            digests.add(catalog[system].get(key))
            if len(digests - {None, ""}) > 1:
                issues.append("Conflicting reference data (" + key + ")")
        if issues:
            reasons[system] = ". ".join(issues)
    return reasons


def _tables(runs):
    models, sizes, paper = _paper()
    catalog = json.loads(DEFAULT_METADATA.read_text())
    excluded = _exclusions(runs, sizes, catalog)
    matched = [s for s in runs[0][1] if s not in excluded]
    multi = len(runs) > 1
    pressure_set = [s for s in sizes if not is_metal_water_interface(s)
                    and catalog[s].get("stress_print_stride", 1) is not None]

    def mean(pairs, systems, key):
        if not systems:
            return None
        values = [_number(pairs[s], key) for s in systems]
        return fmean(values) if None not in values else None

    pressures = [mean(local, pressure_set, PRESSURE) if set(pressure_set).issubset(matched) else None
                 for _, local in runs]
    pressure_ok = any(value is not None for value in pressures)
    pressure_only = pressure_ok and not any(
        mean(local, matched, k) is not None for _, local in runs for k in (RDF, VDOS))
    # Figure S15 excludes Pt/water and retains CuAu in its timing population.
    pressure_timed = [s for s in matched if not is_metal_water_interface(s)]
    timed = pressure_timed if pressure_only else matched

    def cost(pairs, systems):
        values = [_number(pairs[s], COST) for s in systems]
        observed = [value for value in values if value is not None]
        return (fmean(observed) if observed else None), len(observed)

    def aggregate(pairs, model, label, tier, pressure, config=None):
        row = dict(label=label, model=model, custom=config is not None, tier=tier,
                   matched_systems=len(matched))
        if multi:
            row.update(run_id=config["run_id"] if config else None,
                       folder=config["folder"] if config else None,
                       backend=config["backend"] if config else None,
                       mode=("accelerated" if config["accelerated"] else "eager") if config else None,
                       device=(config.get("runtime_device") or config.get("device")) if config else None,
                       dtype=config.get("dtype") if config else None,
                       selected_systems=len(pairs),
                       failed_systems=sum(v["status"] != "ok" for v in pairs.values()) if config else None)
        for key in (RDF, VDOS):
            row[key] = mean(pairs, matched, key)
        row[COST], row["timed_systems"] = cost(pairs, timed)
        if multi and pressure_ok:
            row["pressure_us_per_step_per_atom"], row["pressure_timed_systems"] = cost(pairs, pressure_timed)
        if row[RDF] is not None and len(matched) == len(sizes):
            row[RDF] = round(row[RDF], 3)  # V2 model-level export
        row[PRESSURE] = pressure
        row[COMBINED] = (fmean([row[RDF], row[VDOS], pressure])
                         if len(matched) == len(sizes) and None not in (row[RDF], row[VDOS], pressure)
                         else None)
        return row

    custom = []
    for (config, local), pressure in zip(runs, pressures):
        model = config["model"]
        label = f"{config['run_id']} · {model}" if multi else model
        custom.append(aggregate(local, model, label, None, pressure, config))
    rows = custom + [aggregate(paper[m["model"]], m["model"], m["label"], int(m["tier"]),
                               float(m["pressure"]) if pressure_ok else None) for m in models]
    for key in LABELS:
        values = [r[key] for r in rows if r[key] is not None] if any(
            r[key] is not None for r in custom) else []
        for row in rows:
            row[key + "_rank"] = _rank(row[key], values)
            if multi:
                row[key + "_rank_count"] = len(values) if row[key + "_rank"] is not None else None

    details = []
    for config, local in runs:
        for system, raw in local.items():
            item = dict(system=system, matched=system in matched, status=raw["status"],
                        pressure_status=raw["pressure_status"], natoms=raw["natoms"],
                        n_steps=raw["n_steps"], notes=raw["notes"])
            if multi:
                item.update(run_id=config["run_id"], model=config["model"],
                            exclusion=excluded.get(system, ""))
            item.update({k: raw[k] for k in SCORES})
            for key in (RDF, VDOS):
                baseline = [float(m[system][key]) for m in paper.values()] if item["matched"] else []
                item["paper_median_" + key] = median(baseline) if baseline else None
                cohort = list(baseline)
                if baseline:
                    cohort.extend(r[system][key] for _, r in runs if r[system][key] is not None)
                item[key + "_rank"] = _rank(item[key], cohort)
                if multi:
                    item[key + "_rank_count"] = len(cohort) if item[key + "_rank"] is not None else None
            details.append(item)

    # Prefer the metric with the broadest local coverage, then the V2 metric order.
    priority = (COMBINED, RDF, VDOS, PRESSURE)
    eligible = [k for k in priority if any(r[k] is not None for r in custom)]

    def coverage(key):
        scored = [r for r in frontier_rows(custom, key) if r[key] is not None]
        return sum(r[COST] is not None for r in scored), len(scored)

    y_key = max(eligible, key=coverage, default=None)
    for key in eligible:
        cohort = frontier_rows(rows, key)
        front = pareto_indices(cohort, timing_comparable=False, y_key=key)
        for i, row in enumerate(rows):
            member = i in front if not row["custom"] and cohort[i][COST] is not None else None
            if key == y_key:
                row.update(frontier_metric=key, paper_frontier=member)
            if multi:
                row[LABELS[key].lower() + "_paper_frontier"] = member
    return rows, details, y_key


def build_tables(root):
    """Recompute the paper means on exactly the systems in the comparison."""
    run = _load_run(root)
    return run[0], *_tables([run])


def build_run_tables(roots):
    """Return saved runs, cohort means, per-system measurements and the frontier metric."""
    roots = [Path(p).expanduser().resolve() for p in roots]
    if len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError("Choose at least two distinct saved run directories.")
    runs = []
    for i, root in enumerate(roots, 1):
        try:
            config, local = _load_run(root)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Cannot compare {root}. Check run.json and per_system_metrics.csv. {exc}") from exc
        config.update(run_id=f"R{i}", folder=root.name)
        runs.append((config, local))
    return [config for config, _ in runs], *_tables(runs)


def _export(stage, rows, details, key):
    _write_csv(stage / "model_comparison.csv", list(rows[0]), rows)
    _write_csv(stage / "per_system_comparison.csv", list(details[0]), details)
    return render_plots(rows, stage, y_key=key, y_label=LABELS[key] + " error (%)",
                        per_metric="run_id" in rows[0]) if key else []


def compare(root: Path):
    """Build a portable report from saved metrics. Never load a model or change paper files."""
    from .comparison_report import write_report

    config, rows, details, key = build_tables(root)
    destination = root / "comparison"
    with TemporaryDirectory(dir=root, prefix=".report-") as temp:
        stage = Path(temp) / "comparison"
        stage.mkdir()
        images = _export(stage, rows, details, key)
        write_report(stage, config, rows, details, key, images)
        if destination.exists():
            if not (destination / "report.html").is_file() or destination.is_symlink():
                raise ValueError(f"Unexpected comparison directory {destination}. Choose another output path.")
            archive = root / "superseded" / f"comparison-{time_ns()}"
            archive.parent.mkdir(exist_ok=True)
            destination.rename(archive)
        stage.rename(destination)
    print(f"Matched {rows[0]['matched_systems']} of 14 paper systems.")
    if rows[0][COMBINED] is None:
        print("No combined rank. The paper comparison needs all 14 systems and 12 pressure scores.")
    if (destination / "pareto.png").exists():
        print(f"Pareto plot uses {LABELS[key]} error. Hardware may differ across runs.")
    for k, label in LABELS.items():
        if rows[0][k] is not None:
            print(f"  {label}: {rows[0][k]:.3f}% (rank {rows[0][k + '_rank']}/18)")
    print(f"Comparison report: {destination / 'report.html'}")
    return destination


def _destination(roots, output):
    """Keep reports outside the source runs. Never replace unrelated files."""
    output = Path(output).expanduser()
    if output.is_symlink():
        raise ValueError("Choose an output directory that is not a symlink.")
    dest = output.resolve()
    if any(dest == root or root in dest.parents or dest in root.parents for root in roots):
        raise ValueError("Choose a separate --output-dir outside the input runs.")
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"Expected a directory at {dest}.")
    if dest.exists() and any(dest.iterdir()):
        allowed = {"report.html", "model_comparison.csv", "per_system_comparison.csv",
                   "errors.svg", "errors.png", "pareto.svg", "pareto.png"}
        allowed.update(f"pareto_{name.lower()}.{ext}" for name in LABELS.values() for ext in ("png", "svg"))
        report = dest / "report.html"
        if (any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in dest.iterdir())
                or not report.is_file()):
            raise ValueError(f"Unrelated files in {dest}. Choose a new --output-dir.")
        with report.open("rb") as stream:
            if stream.read(len(REPORT_MARKER)) != REPORT_MARKER.encode("ascii"):
                raise ValueError(f"Unrelated report in {dest}. Choose a new --output-dir.")
    return dest


def compare_runs(roots, output):
    """Stage a self-contained report, preserving earlier reports during refresh."""
    from .run_report import write_run_report

    roots = [Path(p).expanduser().resolve() for p in roots]
    dest = _destination(roots, output)
    configs, rows, details, key = build_run_tables(roots)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".comparison-") as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        images = _export(stage, rows, details, key)
        notes = write_run_report(stage, configs, rows, details, key, images)
        # Recheck after rendering, which can take several seconds.
        _destination(roots, output)
        archive = None
        if dest.exists() and any(dest.iterdir()):
            archive = dest.with_name(f"{dest.name}.previous-{time_ns()}")
            dest.rename(archive)
        try:
            stage.replace(dest)
        except OSError:
            if archive and not dest.exists():
                archive.rename(dest)
            raise
    print(f"Compared {len(roots)} saved runs with {len(rows) - len(roots)} paper models. "
          f"Matched {rows[0]['matched_systems']} of 14 paper systems across all runs.")
    for row in rows[:len(roots)]:
        scores = [f"{label} {row[k]:.3f}% (rank {row[k + '_rank']}/{row[k + '_rank_count']})"
                  for k, label in LABELS.items() if row[k] is not None]
        print(f"  {row['label']}  " + ("  ".join(scores) or "No ranked errors"))
    for note in notes:
        print(note)
    if archive:
        print(f"Previous comparison: {archive}")
    print(f"Comparison report: {dest / 'report.html'}")
    return dest
