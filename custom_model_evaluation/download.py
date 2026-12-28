"""Fetch the public DynaMat release or import original labelled extended XYZ data."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

from paper_v2_configs.system_filters import is_molecular_crystal

from ._files import file_sha256
from .reference_validation import prepare_reference, verify_reference
from .workflow import write_json

# Matbench Discovery data-files.yml, dynamat_v1_0_md_trajectories.
# The published MD5 was checked before pinning the public file's SHA-256.
PUBLIC_URL = "https://figshare.com/files/72655123"
PUBLIC_SHA256 = "811d29ef17bd4c85dff386616ea5e11c964de53aa3582d60ed684ef580880258"
PUBLIC_BYTES = 204385870
PUBLIC_DIRECTORY = ".dynamat"
UNAVAILABLE = {
    "H_1050K_Rupp_QE": "absent from the public release",
    "Pt111w24H2O_380K_Heenen_VASP": "absent from the public release",
    "bulkCuAu_500K-Artrith_VASP": "public data has 625 frames at 2 fs, paper requires 1,105 at 1 fs",
}


def _publish(staged, final):
    """Publish a complete file without clobbering anything already in place."""
    final.parent.mkdir(parents=True, exist_ok=True)
    os.link(staged, final)


def _public_archive(root, work, source):
    cache = root / PUBLIC_DIRECTORY / "dynamat-72655123.h5"
    path = cache if source == "matbench" else Path(source).expanduser()
    if path == cache and not cache.exists():
        print("Downloading the public DynaMat archive (204 MB, cached for all systems)…", flush=True)
        candidate = work / "download.h5"
        with urlopen(PUBLIC_URL, timeout=120) as response, candidate.open("xb") as f:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS for the public archive")
            while block := response.read(1024 * 1024):
                if f.tell() + len(block) > PUBLIC_BYTES:
                    raise ValueError("Unexpected public archive size")
                f.write(block)
        path = candidate
    if path.stat().st_size != PUBLIC_BYTES or file_sha256(path) != PUBLIC_SHA256:
        raise ValueError(f"Public archive size or SHA-256 mismatch for {path}. Check the source or cache.")
    if path == work / "download.h5":
        _publish(path, cache)
        path = cache
    print("Public archive SHA-256 verified.")
    return path


def _public_identity(name, meta):
    return dict(system=name, frames=meta["n_frames"], temperature=meta.get("temperature"),
                timestep=meta.get("timestep"), stride=meta.get("position_print_stride", 1),
                archive_sha256=PUBLIC_SHA256)


def _check_identity(record, name, meta):
    if any(record.get(k) != v for k, v in _public_identity(name, meta).items()):
        raise ValueError(f"Public reference settings differ for {name}. Check --metadata or --ref-root.")


def public_input(root, name, meta):
    """Public inputs are isolated from labelled files and legacy analysis glob patterns."""
    path = root / PUBLIC_DIRECTORY / name / "public.extxyz"
    if not path.is_file():
        return None
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        raise ValueError(f"Missing verification record for {path}. Use --download-data to check the file.")
    record = json.loads(receipt.read_text())
    stat = path.stat()
    _check_identity(record, name, meta)
    if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
        raise ValueError(f"Changed public reference {path}. Verify with --download-data before running.")
    settings = dict(meta, public_reference=True, public_sha256=record["sha256"])
    if is_molecular_crystal(name):
        settings["stress_print_stride"] = None
    return settings, path.resolve()


def _public_file(root, work, name, meta, archive):
    from .public_reference import write_public_reference

    target = root / PUBLIC_DIRECTORY / name / "public.extxyz"
    receipt = target.with_suffix(".json")
    # The original CuZrAl hash covers a labelled XYZ, not the public reconstruction.
    settings = {k: v for k, v in meta.items() if k != "reference_sha256"}
    if target.exists() and receipt.is_file():
        record = json.loads(receipt.read_text())
        _check_identity(record, name, meta)
        if record["sha256"] != file_sha256(target):
            raise ValueError(f"Changed public data in {target.parent}. Use a clean --ref-root.")
        if record["mtime_ns"] != target.stat().st_mtime_ns:
            record["mtime_ns"] = target.stat().st_mtime_ns
            write_json(receipt, record)
        return record
    staged = work / f"{name}.extxyz"
    write_public_reference(archive, staged, name, settings)
    report = verify_reference(staged, name, settings)
    if target.exists():
        if file_sha256(target) != report["sha256"]:
            raise ValueError(f"Unrecognised data at {target}. Choose a clean --ref-root.")
    else:
        _publish(staged, target)
    report.update(**_public_identity(name, meta), mtime_ns=target.stat().st_mtime_ns,
                  verification="pinned archive and checked XYZ")
    write_json(receipt, report)
    return report


def _original_file(source, work, destination, relative, name, meta):
    if destination.exists():
        return verify_reference(destination, name, meta)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        raw = Path(tmp) / "source.extxyz"
        with source().open_file(relative) as stream, raw.open("xb") as f:
            shutil.copyfileobj(stream, f, length=1024 * 1024)
        if meta.get("source_n_frames"):
            staged = Path(tmp) / "selected.extxyz"
            report = prepare_reference(raw, staged, name, meta)
        else:
            staged = raw
            report = verify_reference(raw, name, meta)
        _publish(staged, destination)
        return report


def download_data(args, inputs, *, errors=None):
    """Return ready keys. During preflight, also retain failed keys for the diagnostics table."""
    root = (args.ref_root or args.metadata.parent).expanduser().resolve()
    spec = args.data_source
    public = spec == "matbench" or spec.lower().endswith((".h5", ".hdf5"))
    root.mkdir(parents=True, exist_ok=True)
    ready, problems = [], {}
    with ExitStack() as stack:
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=root)))
        source = None

        def folder():
            nonlocal source
            if source is None:
                from .reference_source import open_source
                source = stack.enter_context(open_source(spec, work))
            return source

        archive = None
        tasks = []
        for name, (meta, selected_path) in inputs.items():
            filename = Path(meta["initfile_path"]).name
            if filename in ("", ".", ".."):
                raise ValueError(f"Invalid reference filename for {name}")
            relative = f"{name}/{filename}"
            # Validate the same existing file selected for the run, including
            # metadata that references an absolute path on an external drive.
            target = selected_path if selected_path.is_file() else root / relative
            if public and not target.exists() and name in UNAVAILABLE:
                message = f"{name} — {UNAVAILABLE[name]}"
                if args.system:
                    problems[name] = f"{UNAVAILABLE[name]}. Supply original data using --ref-root."
                print(f"Unavailable: {message}")
                continue
            tasks.append((name, meta, relative, target))

        requested = [root / PUBLIC_DIRECTORY / name / "public.extxyz"
                     for name, _, _, target in tasks if not target.exists()]
        if public and any(not p.is_file() or not p.with_suffix(".json").is_file() for p in requested):
            archive = _public_archive(root, work, spec)

        if not public and any(is_molecular_crystal(name) for name in inputs):
            for symbol in ("H", "C"):
                relative = f"naphthalene_295K_Sharma_S/isolated_atom_{symbol}.extxyz"
                _original_file(folder, work, root / relative, relative, symbol, {"n_frames": 1, "natoms": 1})

        for i, (name, meta, relative, target) in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] {name}", flush=True)
            try:
                if public and not target.exists():
                    report = _public_file(root, work, name, meta, archive)
                else:
                    report = _original_file(folder, work, target, relative, name, meta)
                ready.append(name)
                print(f"  {report['frames']:,} frames, {report['natoms']} atoms, {report['verification']}")
            except (ValueError, OSError) as exc:
                problems[name] = str(exc)
                if source is None and not public and errors is None:
                    break

    print(f"Verified {len(ready)} of {len(inputs)} selected systems under {root}.")
    if public and requested:
        print("Public inputs support MD, RDF, VDOS and available stress. Energy/force labels are absent.")
    if not ready and not problems:
        raise ValueError("No compatible references. Select another system or use --data-source.")
    if problems:
        if errors is not None:
            errors.update(problems)
            return [name for name in inputs if name in ready or name in problems]
        details = "\n  ".join(f"{name}: {reason}" for name, reason in problems.items())
        raise ValueError("Some references were unavailable or invalid:\n  " + details)
    return ready
