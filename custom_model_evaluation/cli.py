"""Run a built-in or custom interatomic potential on Dyna-Mat systems."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from paper_v2_configs.system_filters import add_molecular_crystal_option, include_system

from . import __version__, presets
from ._files import file_sha256
from .md_eager._ase_runner import DEFAULT_METADATA, safe_model_name
from .model_adapter import Adapter
from .workflow import benchmark, file_info, write_json


METRICS = ("energy-force", "rdf", "vdos", "pressure", "timing")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"Dyna-Mat {__version__}")
    parser.add_argument("--list-models", action="store_true", help="List built-in ASE models and packages")
    parser.add_argument("--model", help="Preset from --list-models, or Python file or module with optional :factory")
    parser.add_argument("--auto-env", action="store_true",
                        help="Use uv to create or reuse an isolated environment for a built-in ASE model")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local weights for mace, chgnet or mattersim")
    parser.add_argument("--head", help="Head name for a local multihead MACE checkpoint")
    parser.add_argument("--name", type=safe_model_name,
                        help="Output label (required for custom Python runs, optional for --check)")
    parser.add_argument("--backend", choices=("ase", "torchsim"), default="ase")
    parser.add_argument("--device", help="e.g. cpu or cuda:0 (default: ASE loader default or TorchSim auto)")
    parser.add_argument("--dtype", choices=("float32", "float64"), help="TorchSim precision (default: float32)")
    parser.add_argument("--accelerated", action="store_true", help="Use the loader's accelerated implementation")
    parser.add_argument("--check", action="store_true",
                        help="Check model predictions on each selected first frame without running MD")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable benchmark progress bars and elapsed time updates")
    parser.add_argument("--quick", action="store_true",
                        help="Test up to ten MD steps without scoring (default: generated silver)")
    parser.add_argument("--system", nargs="+", action="extend", metavar="KEY",
                        help="Metadata keys or unique short names, e.g. bulkAg bulkAu")
    parser.add_argument("--metrics", action="extend", nargs="+", choices=(*METRICS, "all", "rmse", "md"),
                        help="Default: all. Use energy-force alone for static evaluation or timing for MD alone")
    parser.add_argument("--compare-runs", type=Path, nargs="+", action="extend", metavar="DIR",
                        help="Compare two or more saved runs without MD (default output: results/comparison)")
    parser.add_argument("--compare", action="store_true",
                        help="Compare with the paper, or use with --output-dir alone to report on saved results")
    parser.add_argument("--download-data", action="store_true",
                        help="Fetch and verify reference data, optionally before benchmarking")
    parser.add_argument("--data-source", metavar="SOURCE",
                        help="zenodo (default), matbench, local public HDF5, original XYZ folder, URL or ZIP archive")
    parser.add_argument("--metadata", type=Path, help="Alternative md_metadata.json")
    parser.add_argument("--ref-root", type=Path, help="Directory containing <system>/traj.extxyz")
    parser.add_argument("--list-systems", action="store_true", help="Show system keys and local file availability")
    add_molecular_crystal_option(parser)
    parser.add_argument("--output-dir", type=Path, help="Results directory (default: results/NAME, -quick for tests)")
    parser.add_argument("--resume", action="store_true", help="Retry unfinished stages of the same run")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.compare_runs:
        if len(args.compare_runs) < 2:
            parser.error("--compare-runs requires at least two distinct run directories.")
        if any(arg.startswith("--") and arg.partition("=")[0] not in
               {"--compare-runs", "--output-dir"} for arg in argv):
            parser.error("Use --compare-runs with run directories and an optional --output-dir only.")
        args.output_dir = (args.output_dir or Path("results/comparison")).expanduser().absolute()
        return args
    if args.check:
        if not args.model:
            parser.error("--check requires --model. See --list-models for built-in models.")
        if args.quick or args.resume or args.compare or args.list_models or args.list_systems:
            parser.error("Use --check separately from --quick, --resume, --compare and listing commands.")
    if args.auto_env and (args.model not in presets.PRESETS or args.list_systems or args.list_models):
        parser.error("--auto-env requires a built-in --model. See --list-models or omit --auto-env "
                     "for custom Python loaders.")
    if args.list_models:
        if (args.list_systems or args.download_data or args.compare or args.quick or args.model
                or args.name or args.checkpoint or args.head is not None):
            parser.error("Use --list-models separately to see the built-in calculators.")
        return args
    presets.configure(args, parser)
    if args.data_source and not args.download_data:
        parser.error("--data-source requires --download-data")
    args.data_source = args.data_source or "zenodo"
    if args.quick and (args.compare or args.download_data):
        parser.error("Quick tests do not score models. Run --download-data or --compare separately.")
    if args.list_systems:
        if args.download_data or args.compare:
            parser.error("Use --list-systems separately to check availability.")
        return args
    if not args.model and not args.name:
        if args.download_data and not args.compare:
            return args
        if args.compare and args.output_dir and not args.download_data:
            if args.system or args.metrics or args.metadata or args.ref_root:
                parser.error("Saved comparisons use all systems and metrics recorded in --output-dir.")
            args.output_dir = args.output_dir.expanduser().resolve()
            return args
    if not args.model or (not args.name and not args.check):
        parser.error("choose a preset with --model (see --list-models), supply --model and --name "
                     "for a custom loader, use --download-data, or give --compare --output-dir DIR")
    if args.dtype and args.backend != "torchsim":
        parser.error("--dtype is for TorchSim. Set ASE precision in the loader.")
    if args.backend == "torchsim":
        args.dtype = args.dtype or "float32"
    if args.quick and set(args.metrics or ()) - {"md", "timing"}:
        parser.error("--quick only checks MD. Omit --quick to compute benchmark scores.")
    args.require_labels = bool({"energy-force", "rmse"} & set(args.metrics or ()))
    args.require_pressure = "pressure" in (args.metrics or ())
    metrics = set(args.metrics or ["all"])
    if args.quick:
        metrics = {"timing"}
    elif "all" in metrics:
        metrics = set(METRICS)
    elif "rmse" in metrics:
        metrics.add("energy-force")
    if metrics - {"rmse", "energy-force"}:
        metrics.add("timing")
    args.metrics = [name for name in METRICS if name in metrics]
    if args.check:
        return args
    default = Path("results") / (args.name + ("-quick" if args.quick else ""))
    args.output_dir = (args.output_dir or default).expanduser().resolve()
    return args


def select_inputs(args, *, downloading=False, reference_errors=None):
    """Resolve an exact set of files without falling back to a different reference tree."""
    root = args.ref_root.expanduser().resolve() if args.ref_root else None
    metadata = args.metadata or DEFAULT_METADATA
    args.metadata = metadata.expanduser().resolve()
    catalog = json.loads(args.metadata.read_text())
    chosen = []
    for key in args.system or ():
        matches = [name for name in catalog if name.split("_")[0] == key]
        if key in catalog:
            chosen.append(key)
        elif len(matches) == 1:
            chosen.append(matches[0])
        else:
            raise ValueError(f"Unknown or ambiguous system {key!r}. Use --list-systems for exact keys.")
    if not chosen:
        chosen = [name for name in catalog if include_system(name, args.include_molecular_crystals)]
    if not chosen:
        raise ValueError("No systems selected")
    inputs = {}
    for name in dict.fromkeys(chosen):
        safe_model_name(name)
        settings = catalog[name]
        configured = Path(settings["initfile_path"])
        path = (root or args.metadata.parent) / name / configured.name
        if root is None:
            alternate = args.metadata.parent / configured
            if alternate.is_file() and (configured.is_absolute() or not path.exists()):
                path = alternate
        if reference_errors and name in reference_errors:
            settings = dict(settings, reference_error=reference_errors[name])
        elif not downloading and not path.exists():
            from .download import public_input
            try:
                available = public_input(root or args.metadata.parent, name, settings,
                                         getattr(args, "reference_archive", None))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                if not args.check:
                    raise
                settings = dict(settings, reference_error=f"Invalid public reference: {exc}")
                available = None
            if available:
                inputs[name] = available
                continue
        inputs[name] = (settings, path.resolve())
    return inputs


def run(args):
    out = args.output_dir
    manifest = out / "run.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume:
            raise ValueError(f"{out} is not empty. Use --resume or choose a new --output-dir.")
        if not manifest.is_file():
            raise ValueError(f"Cannot resume {out} without its run.json. Choose a new --output-dir.")

    adapter = None
    demo = args.quick and not (args.system or args.metadata or args.ref_root)
    if demo:
        from .demo import prepare_input

        directory = out / "inputs"
        if manifest.exists():
            args.metadata = directory / "md_metadata.json"
        else:
            # Validate the factory before creating a generated input tree.
            adapter = Adapter(args)
            adapter.model
            directory.mkdir(parents=True)
            args.metadata, _ = prepare_input(directory)

    inputs = select_inputs(args)
    missing = [str(path) for _, path in inputs.values() if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError(
            "Missing or empty reference files:\n  " + "\n  ".join(missing)
            + "\nUse --download-data, select downloaded systems with --system, "
              "or try --quick without --system for generated Ag."
        )
    public = [s for s, (m, _) in inputs.items() if m.get("public_reference")]
    if public and "energy-force" in args.metrics:
        if args.require_labels:
            raise ValueError("Public references lack energy/force labels. Supply labelled data for "
                             + ", ".join(public) + " or select --metrics rdf vdos pressure.")
        print("Skipping energy/force RMSE on public references without labels.")
    if adapter is None:
        adapter = Adapter(args)
    config = dict(
        version=1, model=args.name, backend=args.backend, loader=args.model,
        loader_file=str(adapter.module_file),
        loader_sha256=file_sha256(adapter.module_file),
        accelerated=args.accelerated, device=args.device, dtype=args.dtype,
        quick=args.quick, metrics=args.metrics, require_pressure=args.require_pressure,
        systems={name: dict(metadata=m, reference=str(path), **file_info(path))
                 for name, (m, path) in inputs.items()},
    )
    if args.model in presets.PRESETS:
        config["preset"] = presets.manifest(args)
        if args.auto_env:
            config["environment"] = args.environment
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if previous is not None:
        # Preserve the original software version, including manifests that predate it.
        started_with = previous.pop("software_version", None)
        if started_with and started_with != __version__:
            print(f"Resuming a Dyna-Mat {started_with} run with {__version__}.", file=sys.stderr)
        previous_device = previous.pop("runtime_device", None)
        if previous != config:
            raise ValueError("Run settings, loader, checkpoint or inputs differ from run.json. Choose a new --output-dir.")
    # Validate before any timed or penalised stage. Auto-selection may have changed.
    config["runtime_device"] = adapter.runtime_device
    if previous is not None and previous_device != config["runtime_device"]:
        raise ValueError("The resolved device changed. Use the original device or a new --output-dir.")
    out.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        write_json(manifest, dict(config, software_version=__version__))
    status = benchmark(args, inputs, adapter)
    if args.compare or (out / "comparison/report.html").is_file():
        from .comparison import compare
        compare(out)
    return status


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    try:
        if args.compare_runs:
            from .comparison import compare_runs
            compare_runs(args.compare_runs, args.output_dir)
            return 0
        if args.auto_env:
            from .auto_env import launch
            code = launch(args, argv)
            if code is not None:
                return code
        if args.list_models:
            presets.list_models()
            return 0
        if args.list_systems:
            from .download import UNAVAILABLE
            for name, (meta, path) in select_inputs(args).items():
                ready = path.is_file() and path.stat().st_size
                state = ("PUBLIC" if meta.get("public_reference") else "OK") if ready else "MISSING"
                note = f"  ({UNAVAILABLE[name]})" if not ready and name in UNAVAILABLE else ""
                print(f"{state:7s} {name}  {path}{note}")
            return 0
        if args.model in presets.PRESETS:
            presets.package_info(args.model)  # Fail before any data download or output creation.
        reference_errors = {} if args.check else None
        if args.download_data:
            from .download import download_data
            args.system = download_data(args, select_inputs(args, downloading=True), errors=reference_errors)
            if not args.model:
                return 0
        if args.check:
            from .preflight import check
            inputs = select_inputs(args, reference_errors=reference_errors)
            return check(args, inputs, Adapter(args))
        if args.compare and not args.model:
            from .comparison import compare
            compare(args.output_dir)
            return 0
        return run(args)
    except KeyboardInterrupt:
        if args.compare_runs:
            message = "Comparison interrupted. Repeat the command to rebuild the report."
        else:
            message = "Check interrupted." if args.check else "Interrupted. Use --resume to continue a saved run."
        print(message, file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Benchmark setup or reporting failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
