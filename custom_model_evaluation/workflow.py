"""Run each system independently and retain verified outputs across restarts."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean
from time import time_ns

from paper_v2_configs.system_filters import is_metal_water_interface

from . import evaluations, observables
from .md_eager._validation import MDIntegrationError, UnstableTrajectory
from .model_adapter import StressUnavailable
from .progress import Progress


SCORES = ("energy_rmse_ev_atom", "force_rmse_ev_angstrom", "rdf_error_pct", "vdos_error_pct",
          "pressure_error_pct", "pressure_mae_gpa", "us_per_step_per_atom")
FIELDS = ("model", "backend", "mode", "quick", "system", "status", "pressure_status",
          "natoms", "n_steps", "n_frames", "peak_temperature_k", "seconds_per_step", *SCORES, "notes")


def file_info(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _write_csv(path, fields, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _outputs(paths):
    files = {p.name: file_info(p) for p in paths}
    if any(info["size"] == 0 for info in files.values()):
        raise ValueError("Empty stage output")
    return files


def _timing(path, trajectory, system, name):
    import h5py

    with path.open(newline="") as f:
        row, = csv.DictReader(f)
    seconds = float(row["seconds_per_step"])
    steps = int(row["n_steps"])
    if (row["system"] != system or row["calculator"] != name
            or steps <= 0 or not 0 < seconds < math.inf):
        raise ValueError(f"Invalid timing record in {path}")
    with h5py.File(trajectory) as h5:
        nframes, natoms, _ = h5["data/positions"].shape
        if nframes != steps // int(row["record_interval"]) + 1 or not natoms:
            raise ValueError(f"Frame count or atom count mismatch in {trajectory}")
        peak = float(h5.attrs["peak_temperature_K"])
    return dict(natoms=natoms, n_steps=steps, n_frames=nframes, peak_temperature_k=peak,
                seconds_per_step=seconds, us_per_step_per_atom=seconds * 1e6 / natoms)


def _metric_files(stage, folder):
    if stage == "energy-force":
        return [folder / "rmse_frames.csv"]
    files = [folder / f"{stage}_{origin}.csv" for origin in ("reference", "model")]
    if stage == "vdos":
        files += [p.with_suffix(".csv.json") for p in files]
    return files


class Checkpoint:
    """One file per system. A new MD run invalidates all trajectory-dependent scores."""

    def __init__(self, root: Path, system: str, display: Progress):
        self.display = display
        self.path = root / "progress" / f"{system}.json"
        self.metrics = root / "metrics" / system
        self.archive = root / "superseded" / system / str(time_ns())
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def invalidate(self, name):
        self.data.pop(name, None)
        if name == "md":
            for dependent in ("rdf", "vdos", "pressure"):
                self.invalidate(dependent)
        else:
            # A failed retry must not leave obsolete curves in the current results.
            for path in _metric_files(name, self.metrics):
                if path.is_file():
                    self.archive.mkdir(parents=True, exist_ok=True)
                    path.replace(self.archive / path.name)

    def stage(self, name, paths, compute):
        saved = self.data.get(name)
        if saved:
            try:
                if _outputs(paths) == saved["files"]:
                    print(f"  Reusing {name}")
                    return saved["values"]
            except (FileNotFoundError, ValueError):
                pass
        self.invalidate(name)
        write_json(self.path, self.data)
        print(f"  Running {name}", flush=True)
        with self.display.stage(name) as tick:
            values = compute(tick)
            if not all(math.isfinite(x) for x in values.values()):
                raise ValueError(f"Non-finite result from {name}")
            self.data[name] = {"values": values, "files": _outputs(paths)}
            write_json(self.path, self.data)
        return values


def _system(args, model, system, meta, reference, identity, failures, display):
    root = args.output_dir
    checkpoint = Checkpoint(root, system, display)
    label = args.name + ("-ase" if args.backend == "ase" else "")
    folder = root / "trajectories" / system
    trajectory = folder / f"nvt_{label}.h5"
    timing = folder / f"md_timing_{label}.csv"
    out = checkpoint.metrics
    row = dict(identity, system=system, status="ok", pressure_status="not_requested")
    notes = []

    def problem(stage, error, status="error"):
        detail = f"{type(error).__name__}: {error}"
        notes.append(f"{stage}: {detail}")
        if row["status"] == "ok":
            row["status"] = status
        failures.append(dict(system=system, stage=stage, status=status, reason=detail))
        print(f"  {system} {stage}: {detail}", file=sys.stderr)

    def md(tick):
        model.run_md(system, meta, reference, root / "trajectories", progress=tick)
        return _timing(timing, trajectory, system, label)

    if "timing" in args.metrics:
        try:
            row.update(checkpoint.stage("md", [trajectory, timing], md))
        except (MDIntegrationError, UnstableTrajectory) as exc:
            problem("md", exc, "unstable" if isinstance(exc, UnstableTrajectory) else "failed_md")
        except Exception as exc:
            problem("md", exc)
            return dict(row, notes=" | ".join(notes))

    failed_md = row["status"] in {"unstable", "failed_md"}
    for stage in args.metrics:
        if stage == "timing" or (failed_md and stage == "energy-force"):
            continue
        if stage == "energy-force" and meta.get("public_reference"):
            notes.append("Public reference has no energy or force labels")
            continue
        if stage == "pressure":
            if is_metal_water_interface(system) or meta.get("stress_print_stride", 1) is None:
                row["pressure_status"] = "excluded"
                continue
            row["pressure_status"] = "error"
        try:
            if stage == "pressure":
                model.pressure_model  # Check support before reading reference stress.
            if failed_md:
                row[f"{stage}_error_pct"] = 100.0
                if stage == "pressure":
                    row["pressure_status"] = "penalty"
                continue
            out.mkdir(parents=True, exist_ok=True)
            files = _metric_files(stage, out)
            if stage == "energy-force":
                values = checkpoint.stage(stage, files, lambda tick: evaluations.evaluate_rmse(
                    reference, meta, system, model.predict, out, progress=tick))
            elif stage == "pressure":
                values = checkpoint.stage(stage, files, lambda tick: evaluations.evaluate_pressure(
                    reference, trajectory, meta, system, model.stress, out, progress=tick))
                row["pressure_status"] = "ok"
            else:
                kernel = {"rdf": observables.rdf, "vdos": observables.vdos}[stage]
                values = checkpoint.stage(stage, files, lambda _: kernel(reference, trajectory, meta, out))
            row.update(values)
        except StressUnavailable as exc:
            row["pressure_status"] = "unsupported"
            if args.require_pressure:
                problem(stage, exc)
            else:
                notes.append(str(exc))
                print(f"  Skipping pressure: {exc}")
        except Exception as exc:
            problem(stage, exc)
    return dict(row, notes=" | ".join(notes))


def _report(root, identity, rows, failures, total):
    summary = dict(identity, selected=total, processed=len(rows),
                   succeeded=sum(row["status"] == "ok" for row in rows),
                   failed=len({f["system"] for f in failures}))
    for key in SCORES:
        values = [row[key] for row in rows if key in row]
        summary["n_" + key] = len(values)
        summary["mean_" + key] = fmean(values) if values else None
    # Only combine complete observable means. Excluded pressure systems never count.
    eligible = sum(r["pressure_status"] != "excluded" for r in rows)
    summary["combined_error_pct"] = None
    if (total == summary["n_rdf_error_pct"] == summary["n_vdos_error_pct"]
            and eligible and summary["n_pressure_error_pct"] == eligible):
        summary["combined_error_pct"] = fmean([
            round(summary["mean_rdf_error_pct"], 3), summary["mean_vdos_error_pct"],
            summary["mean_pressure_error_pct"]])
    _write_csv(root / "per_system_metrics.csv", FIELDS, rows)
    _write_csv(root / "failed_runs.csv", ("system", "stage", "status", "reason"), failures)
    _write_csv(root / "summary.csv", list(summary), [summary])
    return summary


def benchmark(args, inputs, adapter):
    identity = dict(model=args.name, backend=args.backend,
                    mode="accelerated" if args.accelerated else "eager", quick=args.quick)
    rows, failures = [], []
    display = Progress(args, inputs)
    print(f"Results: {args.output_dir}")
    for i, (system, (meta, reference)) in enumerate(inputs.items(), 1):
        print(f"[{i}/{len(inputs)}] {system}", flush=True)
        row = _system(args, adapter, system, meta, reference, identity, failures, display)
        rows.append(row)
        summary = _report(args.output_dir, identity, rows, failures, len(inputs))
        print(f"  {row['status']}", flush=True)
        display.system_done(i, row["status"] == "ok")
    if args.quick:
        print("Integration test only. No benchmark scores were calculated.")
    else:
        for key, value in summary.items():
            if (key.startswith("mean_") or key == "combined_error_pct") and value is not None:
                print(f"  {key} = {value:.6g}")
    if failures:
        print("See failed_runs.csv for errors. Use --resume to retry.", file=sys.stderr)
    return int(bool(failures))
