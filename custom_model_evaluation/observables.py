"""Score a single trajectory using the same RDF and VDOS kernels as the V2 paper."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path


def _prefix(metadata: dict) -> int | None:
    """Apply the selected frame count and any shorter audited prefix (CuZrAl)."""
    limits = []
    for key in ("n_frames", "vdos_contiguous_prefix_frames"):
        count = metadata.get(key)
        if count is not None:
            if type(count) is not int or count < 1:
                raise ValueError(f"{key} must be a positive integer")
            limits.append(count)
    return min(limits, default=None)


def rdf(ref_path: Path, trajectory: Path, metadata: dict, out: Path) -> dict:
    """Compute all-pair RDFs over the same prefix and return their error in percent."""
    import numpy as np

    # The existing entry point has a hyphenated filename.
    kernel = import_module(
        "paper_v2_configs.rdfs.get-rdf-and-results-by-system-type-same-simulation-length"
    )
    ref = kernel.load_reference_trajectory(ref_path)
    limit = _prefix(metadata) or ref.n_frames
    if limit > ref.n_frames:
        raise ValueError(f"Requested {limit} reference frames but found {ref.n_frames}")
    count = kernel.matched_frame_count(limit, kernel.h5_frame_count(trajectory))
    if not count:
        raise ValueError("RDF needs at least one common position frame")
    if count < ref.n_frames:
        ref = ref[:count]
    model = kernel.load_mlip_trajectory(trajectory, count)
    if ref.n_atoms < 2:
        raise ValueError("RDF needs at least two atoms")
    if [a.element for a in ref.top.atoms] != [a.element for a in model.top.atoms]:
        raise ValueError("Reference and model atomic identities or order differ")

    def curve(traj):
        if not np.isfinite(traj.xyz).all():
            raise ValueError("RDF trajectory has nonfinite coordinates")
        volumes = traj.unitcell_volumes
        if volumes is None or not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError("RDF requires a finite, positive cell volume")
        r, g = kernel.compute_rdf(traj)
        if not np.isfinite(g).all():
            raise ValueError("RDF contains nonfinite values")
        return r, g

    reference_rdf, model_rdf = curve(ref), curve(model)
    error = kernel.rdf_error(reference_rdf, model_rdf)
    kernel.save_rdf_csv(*reference_rdf, out / "rdf_reference.csv")
    kernel.save_rdf_csv(*model_rdf, out / "rdf_model.csv")
    return {"rdf_error_pct": float(error)}


def vdos(ref_path: Path, trajectory: Path, metadata: dict, out: Path) -> dict:
    """Compare matched mass-weighted Welch spectra from unwrapped positions."""
    import numpy as np
    from paper_v2_configs.vdos import get_normalized_VDOS as kernel

    if metadata.get("position_print_stride", 1) != 1:
        raise ValueError("VDOS needs positions recorded at every MD timestep")
    timestep_fs = float(metadata["timestep"])
    limit = _prefix(metadata)
    if limit is not None and limit < 5:
        raise ValueError("VDOS needs at least five common position frames")
    positions = kernel.load_reference_positions(ref_path, contiguous_prefix_frames=limit)
    count = min(len(positions), kernel.h5_frame_count(trajectory))
    if count < 5:
        raise ValueError("VDOS needs at least five common position frames")
    model, _ = kernel.load_mlip_samples(trajectory, count)
    numbers = kernel.load_reference_atomic_numbers(ref_path)
    if not np.array_equal(numbers, kernel.load_mlip_atomic_numbers(trajectory, model.shape[1])):
        raise ValueError("Reference and model atomic identities or order differ")
    masses = kernel.standard_atomic_masses(numbers)

    def spectrum(name, path, samples):
        # The numerical API defaults to a legacy unweighted periodogram.
        # Specify the V2 CLI defaults, including fourfold FFT padding.
        return kernel.spectrum_for_samples(
            out / f"vdos_{name}.csv", samples, timestep_fs,
            samples_are_velocities=False, estimator="welch", weighting="mass",
            masses=masses, pad_factor=4, chunk_size=32, overwrite=True,
            input_identity=kernel.trajectory_identity(path),
        )

    reference_vdos = spectrum("reference", ref_path, positions[:count])
    model_vdos = spectrum("model", trajectory, model)
    error, _ = kernel.vdos_similarity(reference_vdos, model_vdos)
    return {"vdos_error_pct": float(error)}
