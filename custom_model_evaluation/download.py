"""Fetch verified public Dyna-Mat references or import original extended XYZ data."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

from paper_v2_configs.system_filters import is_molecular_crystal

from ._files import file_sha256
from .reference_validation import prepare_reference, verify_reference
from .workflow import write_json


PUBLIC_DIRECTORY = ".dynamat"
UNAVAILABLE = {"H_1050K_Rupp_QE": "absent from the public release"}
MATBENCH_UNAVAILABLE = {
    **UNAVAILABLE,
    "Pt111w24H2O_380K_Heenen_VASP": "absent from Matbench Discovery, use --data-source zenodo",
    "bulkCuAu_500K-Artrith_VASP": "Matbench has 625 frames at 2 fs, use --data-source zenodo for 1,105 at 1 fs",
}


@dataclass(frozen=True)
class Archive:
    source: str
    url: str
    cache: Path
    size: int
    sha256: str

    def xyz(self, root, name):
        return root / PUBLIC_DIRECTORY / self.cache.parent / name / "public.extxyz"

    def unavailable(self, name):
        if self.source == "matbench":
            return MATBENCH_UNAVAILABLE.get(name)
        if is_molecular_crystal(name):
            return "absent from the v2 archive, use --data-source matbench"
        return UNAVAILABLE.get(name)


# Pin the specific release DOI 10.5281/zenodo.25730319, not the latest version.
ZENODO = Archive(
    "zenodo", "https://zenodo.org/api/records/25730319/files/dynamat-v2.h5/content",
    Path("v2/dynamat-v2.h5"), 242280219,
    "7c635ff56d8046cd850147507fab2869a0b02b651ac8ee73d155641012058490",
)
# Preserve the original cache layout and five-decimal conversions for older runs.
MATBENCH = Archive(
    "matbench", "https://figshare.com/files/72655123",
    Path("dynamat-72655123.h5"), 204385870,
    "811d29ef17bd4c85dff386616ea5e11c964de53aa3582d60ed684ef580880258",
)


def _publish(staged, final):
    """Publish a complete file without clobbering anything already in place."""
    final.parent.mkdir(parents=True, exist_ok=True)
    os.link(staged, final)


def _identify(path, candidates):
    size = path.stat().st_size
    digest = None
    for archive in candidates:
        if size == archive.size:
            digest = digest or file_sha256(path)
            if digest == archive.sha256:
                return archive
    raise ValueError(f"Public archive size or SHA-256 mismatch for {path}. Check the source or cache.")


def _public_archive(root, work, archive):
    cache = root / PUBLIC_DIRECTORY / archive.cache
    if cache.exists():
        _identify(cache, (archive,))
    else:
        print(f"Downloading {archive.url} ({archive.size / 1e6:.0f} MB, cached for all systems)…", flush=True)
        candidate = work / "download.h5"
        request = Request(archive.url, headers={"User-Agent": "Dyna-Mat/1.0 (https://doi.org/10.5281/zenodo.25730319)"})
        with urlopen(request, timeout=120) as response, candidate.open("xb") as f:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS for the public archive")
            while block := response.read(1024 * 1024):
                if f.tell() + len(block) > archive.size:
                    raise ValueError("Unexpected public archive size")
                f.write(block)
        _identify(candidate, (archive,))
        _publish(candidate, cache)
    print("Public archive SHA-256 verified.")
    return cache


def _public_identity(name, meta, archive):
    return dict(system=name, frames=meta["n_frames"], temperature=meta.get("temperature"),
                timestep=meta.get("timestep"), stride=meta.get("position_print_stride", 1),
                archive_sha256=archive.sha256)


def _check_identity(record, name, meta, archive):
    if record.get("archive_sha256") != archive.sha256 or archive.unavailable(name):
        raise ValueError(f"Unknown or different public archive for {name}. Use a clean --ref-root.")
    if any(record.get(k) != v for k, v in _public_identity(name, meta, archive).items()):
        raise ValueError(f"Public reference settings differ for {name}. Check --metadata or --ref-root.")


def public_input(root, name, meta, selected=None):
    """Honor an explicit source. Otherwise prefer v2 and still read old caches."""
    for archive in (selected,) if selected else (ZENODO, MATBENCH):
        path = archive.xyz(root, name)
        if path.is_file():
            break
    else:
        return None
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        raise ValueError(f"Missing verification record for {path}. Use --download-data to check the file.")
    record = json.loads(receipt.read_text())
    stat = path.stat()
    _check_identity(record, name, meta, archive)
    if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
        raise ValueError(f"Changed public reference {path}. Verify with --download-data before running.")
    settings = dict(meta, public_reference=True, public_sha256=record["sha256"])
    if is_molecular_crystal(name):
        settings["stress_print_stride"] = None
    return settings, path.resolve()


def _public_file(root, work, name, meta, archive, h5_path):
    from .public_reference import write_public_reference

    target = archive.xyz(root, name)
    receipt = target.with_suffix(".json")
    # The original CuZrAl hash covers a labelled XYZ, not the public reconstruction.
    settings = {k: v for k, v in meta.items() if k != "reference_sha256"}
    if target.exists() and receipt.is_file():
        record = json.loads(receipt.read_text())
        _check_identity(record, name, meta, archive)
        if record["sha256"] != file_sha256(target):
            raise ValueError(f"Changed public data in {target.parent}. Use a clean --ref-root.")
        if record["mtime_ns"] != target.stat().st_mtime_ns:
            record["mtime_ns"] = target.stat().st_mtime_ns
            write_json(receipt, record)
        return record
    staged = work / f"{name}.extxyz"
    write_public_reference(h5_path, staged, name, settings)
    report = verify_reference(staged, name, settings)
    if target.exists():
        if file_sha256(target) != report["sha256"]:
            raise ValueError(f"Unrecognised data at {target}. Choose a clean --ref-root.")
    else:
        _publish(staged, target)
    report.update(**_public_identity(name, meta, archive), mtime_ns=target.stat().st_mtime_ns,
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
    archive = next((a for a in (ZENODO, MATBENCH) if spec in (a.source, a.url)), None)
    h5_path = None
    if archive is None and spec.lower().endswith((".h5", ".hdf5")):
        # Authenticate explicit files even on a cache hit.
        h5_path = Path(spec).expanduser()
        archive = _identify(h5_path, (ZENODO, MATBENCH))
        print("Public archive SHA-256 verified.")
    args.reference_archive = archive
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

        tasks = []
        for name, (meta, selected_path) in inputs.items():
            filename = Path(meta["initfile_path"]).name
            if filename in ("", ".", ".."):
                raise ValueError(f"Invalid reference filename for {name}")
            relative = f"{name}/{filename}"
            # Validate the same existing file selected for the run, including
            # metadata that references an absolute path on an external drive.
            target = selected_path if selected_path.is_file() else root / relative
            if h5_path is not None and archive == ZENODO and target.exists():
                raise ValueError(f"Existing {target} would take precedence over v2. Use a clean --ref-root.")
            reason = archive.unavailable(name) if archive and not target.exists() else None
            if reason:
                if args.system:
                    problems[name] = f"{reason}. Supply original data using --ref-root."
                print(f"Unavailable: {name} — {reason}")
                continue
            tasks.append((name, meta, relative, target))

        requested = [archive.xyz(root, name) for name, _, _, target in tasks
                     if archive and not target.exists()]
        if h5_path is None and any(not p.is_file() or not p.with_suffix(".json").is_file() for p in requested):
            h5_path = _public_archive(root, work, archive)

        if not archive and any(is_molecular_crystal(name) for name in inputs):
            for symbol in ("H", "C"):
                relative = f"naphthalene_295K_Sharma_S/isolated_atom_{symbol}.extxyz"
                _original_file(folder, work, root / relative, relative, symbol, {"n_frames": 1, "natoms": 1})

        for i, (name, meta, relative, target) in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] {name}", flush=True)
            try:
                if archive and not target.exists():
                    report = _public_file(root, work, name, meta, archive, h5_path)
                else:
                    report = _original_file(folder, work, target, relative, name, meta)
                ready.append(name)
                print(f"  {report['frames']:,} frames, {report['natoms']} atoms, {report['verification']}")
            except (ValueError, OSError) as exc:
                problems[name] = str(exc)
                if source is None and not archive and errors is None:
                    break

    print(f"Verified {len(ready)} of {len(inputs)} selected systems under {root}.")
    if requested:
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
