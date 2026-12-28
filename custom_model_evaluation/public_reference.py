"""Convert a group from the verified Matbench Discovery DynaMat archive to ASE XYZ.

The public schema-2 file supplies structure and, for some systems, stress.
It does not supply the energy or force labels needed for static RMSE.
Encoding: github.com/janosh/matbench-discovery/blob/main/matbench_discovery/trajectory.py
"""

from __future__ import annotations

import math
from pathlib import Path

from paper_v2_configs.system_filters import is_molecular_crystal

from .reference_validation import _paper_sizes


CUZRAL = "bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP"
DIVISOR = 100_000
# ASE Voigt order xx, yy, zz, yz, xz, xy to a symmetric 3x3 matrix.
STRESS_MATRIX = (0, 5, 4, 5, 1, 3, 4, 3, 2)


def _validate(group, system, metadata):
    import numpy as np
    from ase.data import chemical_symbols

    if group.attrs.get("schema") != 2 or "positions_scaled" not in group or "positions" in group:
        raise ValueError(f"{system}: expected Matbench Discovery trajectory schema 2")
    positions = group["positions_scaled"]
    if (positions.dtype != np.float32 or positions.scaleoffset is not None
            or positions.attrs.get("divisor") != DIVISOR
            or positions.attrs.get("units") != "angstrom"):
        raise ValueError(f"{system}: invalid positions_scaled encoding")

    count = metadata.get("n_frames")
    if type(count) is not int or count <= 0:
        raise ValueError(f"{system}: invalid reference frame count")
    if positions.ndim != 3 or positions.shape[2] != 3 or not positions.shape[1]:
        raise ValueError(f"{system}: invalid positions shape {positions.shape}")
    frames, natoms, _ = positions.shape
    # Only this audited discontinuity permits a shorter trajectory.
    if frames != count and (system, frames, count) != (CUZRAL, 2718, 1418):
        raise ValueError(f"{system}: public archive has {frames} frames, expected {count}")
    for field, setting in (("dt_fs", "timestep"), ("temperature_kelvin", "temperature")):
        actual, expected = group.attrs.get(field), metadata.get(setting)
        if (actual is None or expected is None or not 0 < float(actual) < math.inf
                or not math.isclose(float(actual), float(expected))):
            raise ValueError(f"{system}: public {field} is {actual}, expected {expected}")

    expected_size = _paper_sizes().get((system, count)) or metadata.get("natoms") or metadata.get("n_atoms")
    if expected_size is not None and natoms != expected_size:
        raise ValueError(f"{system}: public archive has {natoms} atoms, expected {expected_size}")
    required = {"cell": (frames, 3, 3), "atomic_numbers": (natoms,), "pbc": (3,)}
    if "stress" in group or (not is_molecular_crystal(system)
                             and metadata.get("stress_print_stride", 1) is not None):
        required["stress"] = (frames, 6)
    for key, shape in required.items():
        if key not in group or group[key].shape != shape:
            raise ValueError(f"{system}: missing or invalid {key}, expected shape {shape}")

    numbers = group["atomic_numbers"][:]
    if numbers.dtype.kind not in "iu" or numbers.min() < 1 or numbers.max() >= len(chemical_symbols):
        raise ValueError(f"{system}: invalid atomic numbers")
    flags = group["pbc"][:]
    if not np.isin(flags, [0, 1]).all():
        raise ValueError(f"{system}: invalid periodic boundary flags")
    symbols = [chemical_symbols[n] for n in numbers]
    pbc = " ".join("T" if flag else "F" for flag in flags)
    return count, symbols, pbc


def _write_frames(group, handle, count, symbols, pbc):
    import numpy as np

    # One formatting operation per frame, preserving the five decimal places
    # of this exact encoding, including -0.00000. Cell and stress use full precision.
    atom_lines = "".join(f"{s} %.5f %.5f %.5f\n" for s in symbols)
    attributes = f'Properties=species:S:1:pos:R:3 pbc="{pbc}" reference_source=matbench_discovery'
    positions, cells, stress = group["positions_scaled"], group["cell"], group.get("stress")
    for start in range(0, count, 512):
        chunk = slice(start, min(start + 512, count))
        packed = positions[chunk]
        if not np.all(np.abs(packed) <= 2**24) or not np.array_equal(packed, np.rint(packed)):
            raise ValueError(f"{group.name}: invalid scaled positions in chunk starting at {start}")
        xyz = packed.astype(np.float64) / DIVISOR
        lattice = cells[chunk]
        if not np.isfinite(lattice).all() or (np.linalg.det(lattice) == 0).any():
            raise ValueError(f"{group.name}: invalid cell in chunk starting at {start}")
        if stress is not None:
            matrices = stress[chunk][:, STRESS_MATRIX]
            if not np.isfinite(matrices).all():
                raise ValueError(f"{group.name}: invalid stress in chunk starting at {start}")
        for i, coords in enumerate(xyz):
            cell = " ".join(map(str, lattice[i].ravel().tolist()))
            header = f'{len(symbols)}\nLattice="{cell}" {attributes}'
            if stress is not None:
                tensor = " ".join(map(str, matrices[i].tolist()))
                header += f' stress="{tensor}"'
            handle.write(header + "\n")
            handle.write(atom_lines % tuple(coords.ravel()))


def write_public_reference(h5_path: Path, destination: Path, system: str, metadata: dict) -> None:
    """Write one checked system to a new file. The caller authenticates the archive."""
    import h5py

    with h5py.File(h5_path, "r") as archive:
        if system not in archive:
            raise ValueError(f"{system}: absent from the public DynaMat archive")
        group = archive[system]
        args = _validate(group, system, metadata)
        handle = destination.open("x", encoding="ascii", newline="\n")
        try:
            with handle:
                _write_frames(group, handle, *args)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
