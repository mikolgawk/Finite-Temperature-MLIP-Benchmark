"""Built-in eager ASE calculators. Listing them never imports a model package."""

from __future__ import annotations

from functools import partial
from importlib import metadata
from pathlib import Path

from .._files import file_sha256


# Use distinct keys for published weights and user-specified files. CHGNet's
# single preset also accepts a trainer checkpoint in place of the bundled one.
PRESETS = {
    "emt": ("emt", "ASE silver example"),
    "chgnet": ("chgnet", "CHGNet 0.3.0 or --checkpoint FILE"),
    "mace-mp-0": ("mace", "MACE-MP-0 medium"),
    "mace-mpa-0": ("mace", "MACE-MPA-0 medium"),
    "mace-mh-omat": ("mace", "MACE-MH-1, omat_pbe head"),
    "mace": ("mace", "Local MACE --checkpoint FILE [--head NAME]"),
    "mattersim-v1-1m": ("mattersim", "MatterSim v1.0.0 1M"),
    "mattersim-v1-5m": ("mattersim", "MatterSim v1.0.0 5M"),
    "mattersim": ("mattersim", "Local MatterSim --checkpoint FILE"),
    "orb-v2": ("orb", "Orb v2"),
    "orb-v3-omat": ("orb", "Orb v3 conservative inf OMAT"),
    "orb-v3-direct-omat": ("orb", "Orb v3 direct 20 OMAT"),
}

PACKAGES = {
    "emt": "ase==3.27.0",
    "chgnet": "chgnet==0.4.2",
    "mace": "mace-torch==0.3.16",
    "mattersim": "mattersim==1.2.5",
    "orb": "orb-models==0.6.2",
}


def _installed(requirement):
    try:
        return metadata.version(requirement.split("==")[0])
    except metadata.PackageNotFoundError:
        return None


def list_models():
    versions = {family: _installed(spec) or "-" for family, spec in PACKAGES.items()}
    print(f"{'--model':<21} {'Tested package':<22} {'Installed':<12} Calculator")
    for name, (family, description) in PRESETS.items():
        print(f"{name:<21} {PACKAGES[family]:<22} {versions[family]:<12} {description}")
    print("\nTry  python3 benchmark.py --model chgnet --auto-env --quick")
    print("See docs/models.md for installation and local checkpoints.")


def configure(args, parser):
    """Resolve defaults and reject ambiguous options before data downloads."""
    if args.model not in PRESETS:
        if args.checkpoint is not None or args.head is not None:
            parser.error("--checkpoint and --head require a supported preset. See --list-models.")
        return
    if args.backend != "ase" or args.accelerated:
        parser.error("Built-in models use eager ASE. Remove --accelerated and use --backend ase.")
    if args.model in ("mace", "mattersim") and args.checkpoint is None:
        parser.error(f"--model {args.model} requires --checkpoint FILE. See --list-models for pretrained models.")
    if args.checkpoint is not None:
        if args.model not in ("mace", "mattersim", "chgnet"):
            parser.error("For local weights use --model mace, mattersim or chgnet with --checkpoint FILE.")
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file() or not args.checkpoint.stat().st_size:
            parser.error(f"Expected a nonempty checkpoint file at {args.checkpoint}")
    if args.head is not None and (args.model != "mace" or not args.head.strip()):
        parser.error("--head NAME requires --model mace with a local checkpoint and nonempty head name")
    if args.model == "emt" and args.device not in (None, "cpu"):
        parser.error("ASE EMT uses --device cpu")
    args.device = args.device or "cpu"
    args.name = args.name or (args.model + "-custom" if args.checkpoint else args.model)


def package_info(name):
    family = PRESETS[name][0]
    requirement = PACKAGES[family]
    package = requirement.split("==")[0]
    installed = _installed(requirement)
    if installed is None:
        raise ValueError(f"Missing {package} for --model {name}. Add --auto-env to use uv, "
                         f"or install '{requirement}' in the environment running benchmark.py. See docs/models.md.")
    return {"package": package, "version": installed}


def manifest(args):
    """Record the chosen preset, package version and local weights for resume."""
    info = dict(name=args.model, **package_info(args.model))
    if args.checkpoint is not None:
        info.update(checkpoint=str(args.checkpoint), checkpoint_sha256=file_sha256(args.checkpoint),
                    head=args.head)
    return info


def loader(args, load_module):
    family = PRESETS[args.model][0]
    if family == "emt":
        module = load_module(str(Path(__file__).resolve().parents[2] / "examples/ase_emt.py"))
        return module, module.make_calculator
    module = load_module(f"{__name__}.{family}")
    kwargs = {"preset": args.model}
    if args.checkpoint is not None:
        kwargs["checkpoint"] = args.checkpoint
    if args.head is not None:
        kwargs["head"] = args.head
    return module, partial(module.make_calculator, **kwargs)
