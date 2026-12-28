"""Convert a group from either verified Dyna-Mat HDF5 archive to ASE XYZ.

Both schema-2 files supply structures and, where available, stress. The paper
archive also preserves eight-decimal coordinates and the Pt/water constraints.
Neither file supplies energy or force labels for static RMSE.
Encoding: github.com/janosh/matbench-discovery/blob/main/matbench_discovery/trajectory.py
"""

from __future__ import annotations

import math
from pathlib import Path

from paper_v2_configs.system_filters import is_molecular_crystal

from .reference_validation import _paper_sizes


CUZRAL = "bulkCuZrAl_1500K_A.Wadowski-J.Schmidt_VASP"
DIVISOR = 100_000
RESIDUAL_DIVISOR = 100_000_000
# ASE Voigt order xx, yy, zz, yz, xz, xy to a symmetric 3x3 matrix.
STRESS_MATRIX = (0, 5, 4, 5, 1, 3, 4, 3, 2)


def _validate(group, system, metadata):
    import numpy as np
    from ase.data import chemical_symbols
    from paper_v2_configs.pt_water import PT_WATER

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
    if "position_residual" in group:
        residual = group["position_residual"]
        if (residual.shape != positions.shape or residual.dtype != np.int16
                or residual.attrs.get("divisor") != RESIDUAL_DIVISOR
                or residual.attrs.get("units") != "angstrom"):
            raise ValueError(f"{system}: invalid position_residual encoding")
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
    if system == PT_WATER:
        mask, masses = group.get("move_mask"), group.get("masses")
        if (mask is None or mask.shape != (natoms,) or mask.dtype.kind != "b"
                or not np.array_equal(np.sort(numbers[~mask[:]]), np.full(12, 78))):
            raise ValueError(f"{system}: expected a move_mask fixing 12 Pt atoms")
        settings = metadata.get("masses_u", {})
        if masses is None or not np.array_equal(masses[:], [settings.get(s) for s in symbols]):
            raise ValueError(f"{system}: mass settings differ from the reference")
    elif "move_mask" in group:
        raise ValueError(f"{system}: unexpected move_mask")
    pbc = " ".join("T" if flag else "F" for flag in flags)
    return count, symbols, pbc


def _write_frames(group, handle, count, symbols, pbc):
    import numpy as np

    # Preserve the legacy archive's exact XYZ formatting, including signed zero.
    residual = group.get("position_residual")
    source = "dynamat_v2" if residual is not None else "matbench_discovery"
    coordinates = " %.8f" * 3 if residual is not None else " %.5f" * 3
    properties = "species:S:1:pos:R:3"
    flags = [""] * len(symbols)
    if "move_mask" in group:
        properties += ":move_mask:L:1"
        flags = [" T" if free else " F" for free in group["move_mask"][:]]
    atom_lines = "".join(f"{s}{coordinates}{flag}\n" for s, flag in zip(symbols, flags))
    attributes = f'Properties={properties} pbc="{pbc}" reference_source={source}'
    positions, cells, stress = group["positions_scaled"], group["cell"], group.get("stress")
    for start in range(0, count, 512):
        chunk = slice(start, min(start + 512, count))
        packed = positions[chunk]
        if not np.all(np.abs(packed) <= 2**24) or not np.array_equal(packed, np.rint(packed)):
            raise ValueError(f"{group.name}: invalid scaled positions in chunk starting at {start}")
        xyz = packed.astype(np.float64)
        if residual is None:
            xyz /= DIVISOR
        else:
            # Reconstruct the original integer in units of 1e-8 Å before dividing.
            scale = RESIDUAL_DIVISOR // DIVISOR
            delta = residual[chunk]
            if (delta < -scale // 2).any() or (delta > scale // 2).any():
                raise ValueError(f"{group.name}: invalid position residual at frame {start}")
            xyz = (xyz * scale + delta) / RESIDUAL_DIVISOR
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
