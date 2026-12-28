"""Validate Dyna-Mat downloads in a single streaming pass, without importing ASE."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path


CONFIG = Path(__file__).resolve().parents[1] / "paper_v2_configs"
PROPERTIES = re.compile(rb'(?:^|\s)Properties\s*=\s*["\x27]?([^\s"\x27]+)')
LATTICE = re.compile(rb'(?:^|\s)Lattice\s*=\s*["\x27]([^"\x27]+)["\x27]')


@lru_cache(maxsize=1)
def _paper_sizes():
    """Match the exact benchmark keys and frame counts, allowing smaller custom tests."""
    catalog = json.loads((CONFIG / "data/ref-trajs/md_metadata.json").read_text())
    path = CONFIG / "manuscript_figures/pareto_per_atom/source/timings_and_errors.csv"
    with path.open(newline="") as handle:
        return {(row["system"], catalog[row["system"]]["n_frames"]): int(row["natoms"])
                for row in csv.DictReader(handle)}


@lru_cache(maxsize=32)
def _columns(schema):
    fields = schema.split(b":")
    if not fields or len(fields) % 3:
        raise ValueError("malformed extended XYZ Properties header")
    width = 0
    species = positions = None
    real = []
    for i in range(0, len(fields), 3):
        key, kind, count = fields[i:i+3]
        if not count.isdigit() or not 1 <= int(count) <= 1024 or kind not in (b"S", b"I", b"L", b"R"):
            raise ValueError("invalid extended XYZ property type or width")
        count = int(count)
        if key == b"species" and kind == b"S" and count == 1:
            species = width
        if key == b"pos" and kind == b"R" and count == 3:
            positions = width
        if kind == b"R":
            real.extend(range(width, width + count))
        width += count
    if species is None or positions is None:
        raise ValueError("expected species:S:1 and pos:R:3 in Properties")
    return width, species, real


def _check_lattice(header):
    lattice = LATTICE.search(header)
    if lattice is None:
        raise ValueError("missing extended XYZ Lattice for a periodic reference")
    a, b, c, d, e, f, g, h, i = map(float, lattice[1].split())
    volume = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)
    if not math.isfinite(volume) or volume == 0:
        raise ValueError("invalid cell volume")


def _check_hash(actual, expected, label):
    if expected is not None and actual != str(expected).lower():
        raise ValueError(f"{label} SHA-256 mismatch, expected {expected}, got {actual}")


def _inspect(path, system, metadata, allow_source):
    target = metadata.get("n_frames")
    maximum = metadata.get("source_n_frames", target) if allow_source else target
    if type(target) is not int or type(maximum) is not int or not 1 <= target <= maximum:
        raise ValueError(f"{system}: invalid n_frames or source_n_frames")
    paper_size = _paper_sizes().get((system, target))
    natoms = paper_size or metadata.get("natoms") or metadata.get("n_atoms")
    digest = hashlib.sha256()
    identities = []
    frames = 0
    try:
        with Path(path).open("rb") as handle:
            while line := handle.readline(128):
                if not line.strip():
                    # Only allow blank lines at the end, where ASE stops reading.
                    digest.update(line)
                    while line := handle.readline(128):
                        if line.strip():
                            raise ValueError("unexpected blank line between frames")
                        digest.update(line)
                    break
                if frames >= maximum:
                    raise ValueError(f"expected {maximum} frames, found additional data")
                if not line.strip().isdigit() or int(line) < 1:
                    raise ValueError("expected a positive XYZ atom count (check for a login page or archive)")
                if natoms is None:
                    natoms = int(line)
                if int(line) != natoms:
                    raise ValueError(f"expected {natoms} atoms, found {int(line)}")
                header = handle.readline(1024 * 1024)
                match = PROPERTIES.search(header)
                if not match:
                    raise ValueError("missing extended XYZ Properties header")
                if paper_size or b"Lattice=" in header:
                    _check_lattice(header)
                width, species, real = _columns(match[1])
                digest.update(line)
                digest.update(header)
                for index in range(natoms):
                    atom = handle.readline(16384)
                    fields = atom.split()
                    if len(fields) != width:
                        raise ValueError(f"atom {index + 1} expected {width} columns, got {len(fields)}")
                    symbol = fields[species]
                    if frames == 0:
                        if not re.fullmatch(rb"[A-Z][a-z]?", symbol):
                            raise ValueError(f"invalid element symbol at atom {index + 1}")
                        if system in ("H", "C") and symbol != system.encode():
                            raise ValueError(f"expected isolated {system} atom")
                        identities.append(symbol)
                    elif identities[index] != symbol:
                        raise ValueError(f"element or atom order changed at atom {index + 1}")
                    for column in real:
                        if not math.isfinite(float(fields[column])):
                            raise ValueError(f"non-finite value at atom {index + 1}")
                    digest.update(atom)
                frames += 1
                if frames == target:
                    prefix_size, prefix_sha = handle.tell(), digest.hexdigest()

            if frames not in (target, maximum):
                raise ValueError(f"expected {target} frames, found {frames}")
            if frames == target:
                prefix_size, prefix_sha = handle.tell(), digest.hexdigest()
            else:
                _check_hash(digest.hexdigest(), metadata.get("vdos_reference_sha256"), "source")
            trusted = metadata.get("reference_sha256")
            _check_hash(prefix_sha, trusted, "reference")
    except ValueError as exc:
        raise ValueError(f"{system} ({path}, {frames} complete frames): {exc}") from exc
    return dict(sha256=prefix_sha, bytes=prefix_size, frames=target, natoms=natoms,
                verification="SHA-256 matched" if trusted else "structure only")


def verify_reference(path: Path, system: str, metadata: dict) -> dict:
    """Check frame and atom counts, columns, element order and optional reference hash."""
    return _inspect(path, system, metadata, allow_source=False)


def prepare_reference(source: Path, destination: Path, system: str, metadata: dict) -> dict:
    """Copy the checked prefix to a new file, accepting either CuZrAl release.

    The archived 2,718-frame file has its own digest under vdos_reference_sha256.
    The canonical 1,418-frame file is a byte-exact prefix, checked separately.
    """
    report = _inspect(source, system, metadata, allow_source=True)
    remaining = report["bytes"]
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("xb") as dst:
        try:
            while remaining:
                block = src.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f"{system}: source truncated while copying")
                dst.write(block)
                digest.update(block)
                remaining -= len(block)
            _check_hash(digest.hexdigest(), report["sha256"], system)
            dst.flush()
        except BaseException:
            dst.close()
            destination.unlink(missing_ok=True)
            raise
    return report
