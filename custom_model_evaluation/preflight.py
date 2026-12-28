"""First-frame checks for an actual benchmark selection. No dynamics or output files."""

from __future__ import annotations

import shutil
import sys
from time import perf_counter

import numpy as np
from ase.calculators.calculator import Calculator
from ase.io import read

from paper_v2_configs.e_f_rmses.rmse_ase_scripts.ase_rmse import reference
from paper_v2_configs.pressures.pressure_evaluator import _stress_matrix
from paper_v2_configs.pt_water import apply_reference_settings, initialize_md
from paper_v2_configs.system_filters import is_metal_water_interface

from .download import UNAVAILABLE
from .evaluations import _offsets
from .md_eager._ase_runner import synchronize_accelerator
from .model_adapter import StressUnavailable
from .progress import Progress


def _validate(energy, forces, count):
    if np.shape(energy) != () or np.shape(forces) != (count, 3):
        raise ValueError(f"Expected scalar energy and forces of shape ({count}, 3), "
                         f"received {np.shape(energy)} and {np.shape(forces)}")
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError("Non-finite energy or forces")


def _predict_ms(adapter, atoms, name, meta, md):
    """Time a fresh call after warm-up. Reset ASE to avoid timing a cache hit."""
    model = adapter.model
    if adapter.torchsim and md:
        import torch_sim as ts
        from .md_eager._torchsim_runner import SEED, make_integrator, validate_prediction

        # Match the MD state, including slab constraints, without starting integration.
        integrator, init, _ = make_integrator(ts, meta["thermostat_type"], meta["thermostat_coupling_constant"])
        state, _, _ = initialize_md(atoms, name, meta, adapter.device, adapter.dtype, SEED, integrator, init)

        def predict():
            # The MD reporter needs batched energy. The static adapter flattens it.
            validate_prediction(model(state), len(atoms))
    elif adapter.torchsim:
        def predict():
            _validate(*adapter.predict(atoms), len(atoms))
    else:
        if md:
            apply_reference_settings(atoms, name, meta)
        atoms.calc = model

        def predict():
            # Check the raw shape before conversion to float can hide length-one arrays.
            _validate(atoms.get_potential_energy(), atoms.get_forces(apply_constraint=False), len(atoms))

    predict()
    if not adapter.torchsim:
        if callable(getattr(model, "reset", None)):
            model.reset()
        else:
            Calculator.reset(model)
    device = adapter.runtime_device
    synchronize_accelerator(device)
    start = perf_counter()
    predict()
    synchronize_accelerator(device)
    return (perf_counter() - start) * 1000


def _pressure(adapter, atoms):
    # Match workflow._system: unsupported calculators skip the reference stress check.
    adapter.pressure_model
    try:
        raw = (atoms.info["REF_stress"] if "REF_stress" in atoms.info
               else atoms.get_stress(voigt=False, include_ideal_gas=False))
        _stress_matrix(raw)
    except Exception as exc:
        raise ValueError(f"Missing or invalid reference stress. {exc}") from exc
    _stress_matrix(adapter.stress(atoms))


def _system(args, name, meta, path, adapter, row, notes):
    if meta.get("reference_error"):
        row["Reference"] = "missing" if name in UNAVAILABLE and not path.exists() else "invalid"
        raise ValueError(meta["reference_error"])
    if not path.is_file():
        row["Reference"] = "missing"
        hint = (f"The public release is incompatible ({UNAVAILABLE[name]}). Supply originals using --ref-root."
                if name in UNAVAILABLE else "Use --download-data or provide --ref-root.")
        raise FileNotFoundError(f"Missing reference {path}. {hint}")
    if not path.stat().st_size:
        row["Reference"] = "empty"
        raise ValueError(f"Empty reference {path}. Provide a complete trajectory.")
    row["Reference"] = "invalid"
    try:
        atoms = read(path, index=0)
    except Exception as exc:
        raise ValueError(f"Cannot read the first frame from {path} ({type(exc).__name__}). {exc}") from exc
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError(f"Empty or non-finite first structure in {path}")
    row["Atoms"] = str(len(atoms))
    row["Elements"] = ",".join(sorted(set(atoms.get_chemical_symbols())))
    public = meta.get("public_reference")
    row["Reference"] = "public" if public else "local"
    errors = []
    if "energy-force" in args.metrics:
        if public:
            row["Labels"] = "missing" if args.require_labels else "skipped"
            if args.require_labels:
                errors.append("Public data lacks energy and force labels. Supply labelled references "
                              "or omit the explicit RMSE request.")
        else:
            try:
                _validate(*reference(atoms), len(atoms))
                row["Labels"] = "OK"
            except Exception as exc:
                row["Labels"] = "invalid"
                errors.append(f"Missing or invalid reference energy/force labels. {exc} "
                              "Supply labelled data or select MD metrics only.")

    md = "timing" in args.metrics
    try:
        row["E/F ms"] = f"{_predict_ms(adapter, atoms.copy(), name, meta, md):.3f}"
        row["E/F"] = "OK"
    except Exception as exc:
        row["E/F"] = "FAIL"
        errors.append(f"Energy/forces failed for {row['Elements']} ({type(exc).__name__}). {exc}")

    if row["Labels"] == "OK" and row["E/F"] == "OK":
        # Exercise the same isolated-atom corrections as RMSE, outside the timed call.
        try:
            _offsets(path, name, adapter.predict)
        except ValueError as exc:
            errors.append(f"Energy/force RMSE unavailable. {exc}. "
                          "Use --metrics rdf vdos to check the model without static RMSE or pressure.")

    if "pressure" in args.metrics:
        if is_metal_water_interface(name) or meta.get("stress_print_stride", 1) is None:
            row["Stress"] = "excluded"
        elif row["E/F"] == "OK":
            try:
                _pressure(adapter, atoms)
                row["Stress"] = "OK"
            except StressUnavailable as exc:
                row["Stress"] = "unsupported"
                if args.require_pressure:
                    errors.append(f"Pressure requires stress. {exc}")
                else:
                    notes.append(f"{name} skipped optional pressure. {exc}")
            except Exception as exc:
                row["Stress"] = "FAIL"
                errors.append(f"Pressure check failed ({type(exc).__name__}). {exc}")
    if errors:
        raise ValueError(" ".join(errors))


def _print_table(columns, rows):
    """Keep long metadata keys intact and align values in narrow terminals."""
    widths = {key: max(len(key), *(len(row[key]) for row in rows)) for key in columns}
    width = sum(widths.values()) + 2 * (len(columns) - 1)
    stacked = sys.stdout.isatty() and width > shutil.get_terminal_size().columns
    keys = columns[1:] if stacked else columns
    for record in [dict(zip(columns, columns)), *rows]:
        if stacked:
            print(record["System"])
        print(("  " if stacked else "") + "  ".join(record[k].ljust(widths[k]) for k in keys).rstrip())


def check(args, inputs, adapter):
    """Return 1 for any system failure. Global model setup errors go to the CLI."""
    device = adapter.runtime_device or args.device or "device unspecified by loader"
    print(f"Checking {args.name or args.model} ({args.backend}, {device}), "
          "first reference frame and any required RMSE corrections", flush=True)
    columns = ("System", "Reference", "Atoms", "Elements", "Labels", "E/F", "Stress", "E/F ms", "Result")
    rows, notes = [], []
    with Progress(args, inputs).stage("check") as tick:
        for name, (meta, path) in inputs.items():
            row = dict.fromkeys(columns, "-")
            row["System"] = name
            try:
                _system(args, name, meta, path, adapter, row, notes)
                row["Result"] = "OK"
            except Exception as exc:
                row["Result"] = "FAIL"
                notes.append(f"{name} failed. {exc}")
            rows.append(row)
            if tick:
                tick(len(rows), len(inputs))

    _print_table(columns, rows)
    print("E/F ms measures one energy and force call after warm-up, including validation "
          "and excluding stress and isolated-atom checks.")
    if any(row["Labels"] == "skipped" for row in rows):
        print("Skipped RMSE on public references without energy and force labels.")
    for note in notes:
        print("  " + " ".join(note.split()))
    ready = sum(row["Result"] == "OK" for row in rows)
    print(f"{ready}/{len(rows)} systems ready. No MD or benchmark scores were computed.")
    return int(ready != len(rows))
