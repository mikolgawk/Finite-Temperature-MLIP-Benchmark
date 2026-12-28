#!/usr/bin/env python3
"""Evaluate stresses on saved MLIP HDF5 frames without running MD."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from md_success import torchsim_md_succeeded
from trajectory_io import read_pbc
from system_filters import (
    add_molecular_crystal_option,
    include_pressure_system,
    is_molecular_crystal,
    filter_pressure_systems,
)


_ARGS = None
_SCRIPT = None
_BACKEND = None


def _pressure_root(script: Path) -> Path:
    return next(parent for parent in script.parents if parent.name == "pressures")


def early_cli(script, backend: str, *, default_traj_dir: Path | None = None) -> None:
    """Parse lightweight CLI options before importing a model's dependencies."""
    global _ARGS, _SCRIPT, _BACKEND
    _SCRIPT = Path(script).resolve()
    _BACKEND = backend
    root = _pressure_root(_SCRIPT)
    data = root.parent / "data"
    accelerated = "md_accelerated" in _SCRIPT.parts
    family = "md_accelerated" if accelerated else "md_eager"
    mode = "accelerated" if accelerated else "eager"
    default_trajectories = default_traj_dir if default_traj_dir is not None else data / (
        f"mlip-trajs-{backend}-{mode}"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj-dir", type=Path, default=default_trajectories)
    parser.add_argument("--ref-dir", type=Path, default=data / "ref-trajs")
    parser.add_argument("--metadata", type=Path, default=data / "ref-trajs" / "md_metadata.json")
    parser.add_argument(
        "--output-dir", type=Path,
        default=root / "results" / backend / family,
    )
    parser.add_argument(
        "--trajectory-model",
        help="Trajectory identifier after nvt_; normally inferred from the pressure model name.",
    )
    parser.add_argument(
        "--system",
        dest="systems",
        action="append",
        metavar="NAME",
        help=(
            "Evaluate only this system and merge it into existing CSV outputs; "
            "repeat the option to select multiple systems."
        ),
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--debug", action="store_true")
    add_molecular_crystal_option(parser)
    _ARGS = parser.parse_args()
    if _ARGS.max_frames is not None and _ARGS.max_frames < 1:
        parser.error("--max-frames must be positive")
    if _ARGS.systems and _ARGS.max_frames is not None:
        parser.error(
            "--max-frames cannot be combined with --system because a partial "
            "retry would replace the system's complete CSV rows"
        )


def _trajectory_model(model_name: str) -> str:
    """Map stress-enabled evaluator names back to production trajectory names."""
    name = model_name.replace("-force-only", "").replace("-stress", "")
    if name.endswith("-eager"):
        name = name.removesuffix("-eager")
    if name == "nequip-oam-l":
        return "nequip"
    return name


def _trajectory_paths(directory: Path, model_name: str) -> list[Path]:
    """Match model aliases and tags, preferring ASE files over legacy names."""
    expected = _trajectory_model(model_name.removesuffix("-ase"))
    matches = sorted(
        path
        for path in directory.rglob("nvt_*.h5")
        if _trajectory_model(path.stem.removeprefix("nvt_").removesuffix("-ase")) == expected
    )
    ase_directories = {path.parent for path in matches if path.stem.endswith("-ase")}
    return [
        path for path in matches
        if path.stem.endswith("-ase") or path.parent not in ase_directories
    ]


def _stress_matrix(value):
    import numpy as np

    stress = np.asarray(value, dtype=float).squeeze()
    if stress.shape == (6,):
        xx, yy, zz, yz, xz, xy = stress
        stress = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    elif stress.size == 9:
        stress = stress.reshape(3, 3)
    if stress.shape != (3, 3) or not np.isfinite(stress).all():
        raise ValueError(f"invalid stress tensor with shape {stress.shape}")
    # Some TorchSim adapters return the raw derivative with respect to a full
    # deformation matrix.  Project it onto the symmetric Cauchy-stress tensor,
    # matching the off-diagonal averaging used by ASE's Voigt conversion.
    return 0.5 * (stress + stress.T)


def _pressure_row(stress, system: str) -> dict[str, object]:
    import numpy as np

    matrix = _stress_matrix(stress)
    components = ("xx", "yy", "zz", "yz", "xz", "xy")
    indices = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    is_2d = system.split("_")[0] == "TiSe2"
    diagonal = np.diag(matrix)[:2] if is_2d else np.diag(matrix)
    return {
        **{
            f"stress_{component}_eV_A3": float(matrix[i, j])
            for component, (i, j) in zip(components, indices)
        },
        "pressure_GPa": -float(np.mean(diagonal)) * 160.21766208,
        "pressure_mode": "2d" if is_2d else "3d",
        "plane_used": "xy" if is_2d else "",
        "stress_kind": "potential",
    }


def _frames(path: Path, meta: dict[str, object], limit: int | None):
    """Yield ASE frames from the repository's TorchSim HDF5 schema."""
    import h5py
    import numpy as np
    from ase import Atoms

    with h5py.File(path, "r") as handle:
        data = handle["data"]
        positions = data["positions"]
        cells = data["cell"]
        numbers = np.asarray(data["atomic_numbers"][0], dtype=int)
        pbc = np.asarray(read_pbc(data["pbc"]), dtype=bool)
        steps = (
            np.asarray(handle["steps/positions"]).reshape(-1)
            if "steps/positions" in handle
            else np.arange(len(positions)) * int(meta.get("position_print_stride") or 1)
        )
        count = min(len(positions), limit) if limit is not None else len(positions)
        if len(cells) != len(positions) or len(steps) != len(positions):
            raise ValueError("positions, cells, and recorded steps have different lengths")
        timestep = float(meta["timestep"])
        for index in range(count):
            # TorchSim serializes cell vectors as columns; ASE expects rows.
            atoms = Atoms(numbers=numbers, positions=positions[index], cell=cells[index].T, pbc=pbc)
            yield index, float(steps[index]), float(steps[index]) * timestep, atoms


def _frame_count(path: Path, limit: int | None) -> int:
    """Return the number of saved trajectory frames that will be evaluated."""
    import h5py

    with h5py.File(path, "r") as handle:
        count = len(handle["data/positions"])
    return min(count, limit) if limit is not None else count


def _write_csv_records(path: Path, records, replace_systems: set[str], include_molecular_crystals: bool = False) -> None:
    """Write records, replacing selected systems in an existing CSV when requested."""
    import pandas as pd

    new = filter_pressure_systems(pd.DataFrame(records), include_molecular_crystals)
    if new.empty:
        return
    if replace_systems and path.exists():
        old = filter_pressure_systems(pd.read_csv(path), include_molecular_crystals)
        if "system" not in old.columns or "system" not in new.columns:
            raise ValueError(f"cannot merge {path}: missing system column")
        old = old.loc[~old["system"].isin(replace_systems)]
        new = pd.concat([old, new], ignore_index=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    new.to_csv(temporary, index=False)
    temporary.replace(path)


def _failure_system(failure: dict[str, object]) -> str | None:
    file = failure.get("file")
    return Path(file).parent.name if isinstance(file, str) else None


def _reference_pressures(path: Path, meta: dict[str, object]):
    from pressure_pipeline import read_stress_frames

    return read_stress_frames(path, meta)


def _run(model_name: str, predict, engine: str) -> None:
    import numpy as np
    import pandas as pd
    args = _ARGS
    if args is None:
        raise RuntimeError("early_cli() must be called before run_pressure()")
    trajectory_model = _trajectory_model(args.trajectory_model or model_name)
    paths = _trajectory_paths(args.traj_dir, trajectory_model)
    if _BACKEND == "torchsim":
        paths = [path for path in paths if torchsim_md_succeeded(path)]
    paths = [path for path in paths if include_pressure_system(
        path.parent.name, getattr(args, "include_molecular_crystals", False)
    )]
    if not paths:
        raise SystemExit(
            f"No trajectories for {trajectory_model!r} found under {args.traj_dir}"
        )
    requested_systems = set(getattr(args, "systems", None) or ())
    if requested_systems:
        available_systems = {path.parent.name for path in paths}
        missing_systems = requested_systems - available_systems
        if missing_systems:
            missing = ", ".join(sorted(missing_systems))
            raise SystemExit(f"No {trajectory_model!r} trajectories found for: {missing}")
        paths = [path for path in paths if path.parent.name in requested_systems]
    metadata = json.loads(args.metadata.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{trajectory_model}_same-simulation-length_pressure_per_frame.csv"
    full_output = args.output_dir / f"{trajectory_model}_stress_per_frame.csv"
    summary_output = args.output_dir / f"{trajectory_model}_same-simulation-length_pressure_trajectory_summary.csv"
    failure_output = args.output_dir / f"{trajectory_model}_pressure_failures.json"
    reference_output = args.output_dir / "references" / f"{trajectory_model}.csv"
    if requested_systems:
        missing_outputs = [
            path
            for path in (output, full_output, summary_output, reference_output)
            if not path.exists()
        ]
        if missing_outputs:
            missing = ", ".join(str(path) for path in missing_outputs)
            raise SystemExit(
                "--system performs a merge-safe retry and requires existing outputs; "
                f"missing: {missing}"
            )
    if (output.exists() and full_output.exists() and summary_output.exists()
            and not failure_output.exists() and not args.force
            and not requested_systems):
        cached = pd.read_csv(summary_output)
        cached_systems = set(cached["system"])
        selected_systems = {path.parent.name for path in paths}
        selected_crystals = {system for system in selected_systems if is_molecular_crystal(system)}
        ref_lengths = cached["system"].map(
            {system: meta.get("n_frames") for system, meta in metadata.items()}
        )
        exceeds_reference = "reference_frames_used" in cached and (
            cached["reference_frames_used"] > ref_lengths
        ).any()
        if cached_systems <= selected_systems and selected_crystals <= cached_systems and not exceeds_reference:
            print(f"{output} exists; use --force to recompute.")
            return
        print(f"{output} uses a different system selection or reference length; recomputing.")

    preserved_failures = []
    if requested_systems and failure_output.exists():
        previous_failures = json.loads(failure_output.read_text())
        if not isinstance(previous_failures, list):
            raise ValueError(f"expected a list of failures in {failure_output}")
        preserved_failures = [
            failure
            for failure in previous_failures
            if _failure_system(failure) not in requested_systems
            and include_pressure_system(_failure_system(failure), getattr(args, "include_molecular_crystals", False))
        ]

    progress_enabled = not args.no_progress
    if progress_enabled:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            print("[WARN] tqdm is not installed; continuing without progress bars")
            progress_enabled = False

    if progress_enabled:
        path_iterator = tqdm(
            paths,
            desc=f"{trajectory_model}: trajectories",
            unit="trajectory",
            dynamic_ncols=True,
        )
        progress_print = tqdm.write
    else:
        path_iterator = paths
        progress_print = print

    full_rows, rows, reference_rows, summaries, failures = [], [], [], [], []
    for path in path_iterator:
        system = path.parent.name
        try:
            meta = metadata[system]
            if (
                "stress_print_stride" in meta
                and meta["stress_print_stride"] is None
            ):
                progress_print(f"SKIPPED {system}: reference trajectory has no stress")
                continue
            reference_path = args.ref_dir / system / "traj.extxyz"
            reference = _reference_pressures(reference_path, meta)
            model_rows = []
            frame_iterator = _frames(path, meta, args.max_frames)
            if progress_enabled:
                frame_iterator = tqdm(
                    frame_iterator,
                    total=_frame_count(path, args.max_frames),
                    desc=system,
                    unit="frame",
                    leave=False,
                    dynamic_ncols=True,
                )
            calculator_state = None
            for index, step, time_fs, atoms in frame_iterator:
                try:
                    stress, calculator_state = predict(atoms, calculator_state)
                    model_rows.append({
                        "frame_index": index,
                        "step": step,
                        "time_fs": time_fs,
                        "trajectory_file": str(path.resolve()),
                        "system": system,
                        "calculator": model_name,
                        "engine": engine,
                        **_pressure_row(stress, system),
                    })
                except Exception as exc:
                    failures.append({"file": str(path), "frame": index, "error": str(exc)})
                    if args.debug:
                        import traceback
                        traceback.print_exc()
            if not model_rows:
                raise ValueError("no frames were evaluated successfully")
            full_rows.extend(model_rows)
            model = pd.DataFrame(model_rows)
            start = max(float(reference.time_fs.min()), float(model.time_fs.min()))
            end = min(float(reference.time_fs.max()), float(model.time_fs.max()))
            if end < start:
                raise ValueError("reference and model trajectories have no overlapping time")
            matched = model.loc[model.time_fs.between(start - 1e-8, end + 1e-8)].copy()
            matched_ref = reference.loc[
                reference.time_fs.between(start - 1e-8, end + 1e-8)
            ].copy()
            matched_ref["mlip_model"] = trajectory_model
            rows.extend(matched.to_dict("records"))
            reference_rows.extend(matched_ref.to_dict("records"))
            values = matched.pressure_GPa.to_numpy(dtype=float)
            reference_values = matched_ref.pressure_GPa.to_numpy(dtype=float)
            summaries.append({
                "system": system,
                "mlip_model": trajectory_model,
                "calculator": model_name,
                "engine": engine,
                "trajectory_file": str(path.resolve()),
                "mlip_frames_total": len(model),
                "mlip_frames_used": len(matched),
                "reference_frames_used": len(matched_ref),
                "matched_start_fs": start,
                "matched_end_fs": end,
                "pressure_mean_GPa": float(np.mean(values)),
                "pressure_std_GPa": float(np.std(values)),
                "pressure_min_GPa": float(np.min(values)),
                "pressure_max_GPa": float(np.max(values)),
                "pressure_ref_mean_GPa": float(np.mean(reference_values)),
                "signed_mean_error_GPa": float(np.mean(values) - np.mean(reference_values)),
                "absolute_mean_error_GPa": float(abs(np.mean(values) - np.mean(reference_values))),
            })
            progress_print(
                f"{system}: evaluated {len(model)} frames; matched {len(matched)}"
            )
        except Exception as exc:
            failures.append({"file": str(path), "error": str(exc)})
            progress_print(f"FAILED {path}: {exc}")
            if args.debug:
                import traceback
                traceback.print_exc()

    if rows:
        _write_csv_records(full_output, full_rows, requested_systems,
                           getattr(args, "include_molecular_crystals", False))
        _write_csv_records(output, rows, requested_systems,
                           getattr(args, "include_molecular_crystals", False))
        _write_csv_records(summary_output, summaries, requested_systems,
                           getattr(args, "include_molecular_crystals", False))
        reference_dir = args.output_dir / "references"
        reference_dir.mkdir(exist_ok=True)
        _write_csv_records(reference_output, reference_rows, requested_systems,
                           getattr(args, "include_molecular_crystals", False))
    reported_failures = [*preserved_failures, *failures]
    if reported_failures:
        failure_output.write_text(json.dumps(reported_failures, indent=2) + "\n")
    else:
        failure_output.unlink(missing_ok=True)
    if failures:
        raise SystemExit(f"Pressure evaluation incomplete: {len(failures)} failures; see {failure_output}")
    if not rows:
        raise SystemExit("No pressure rows were produced")
    action = "Updated" if requested_systems else "Saved"
    print(f"{action} {output}")
    print(f"{action} {full_output}")
    print(f"{action} {summary_output}")


def run_ase_pressure(model_name, make_calculator, engine="ase", *, per_system_calculator=False, **_):
    """Evaluate ASE-calculator stress on saved frames, without integration."""
    shared_calculator = None

    def predict(atoms, calculator):
        import numpy as np

        nonlocal shared_calculator

        if per_system_calculator:
            if calculator is None:
                calculator = make_calculator()
        else:
            if shared_calculator is None:
                shared_calculator = make_calculator()
            calculator = shared_calculator
        frame = atoms.copy()
        frame.info["charge"] = int(frame.info.get("charge", 0))
        frame.info["spin"] = int(frame.info.get("spin", 0))
        frame.calc = calculator
        return np.asarray(frame.get_stress(voigt=False, include_ideal_gas=False)).copy(), calculator

    _run(model_name, predict, engine)


def run_torchsim_pressure(model_name, model, engine="torchsim", *, state_dtype=None, **_):
    """Evaluate a TorchSim model's stress on saved frames, without integration."""
    def predict(atoms, state):
        import numpy as np
        import torch
        import torch_sim as ts

        dtype = state_dtype if state_dtype is not None else torch.float32
        state = ts.initialize_state(atoms, torch.device("cuda"), dtype)
        result = model(state)
        if "stress" not in result:
            raise ValueError("model result does not contain stress")
        stress = result["stress"].detach().cpu().numpy()
        if stress.size != 9:
            raise ValueError(f"unexpected stress shape {stress.shape}")
        return np.asarray(stress).reshape(3, 3).copy(), state

    _run(model_name, predict, engine)
