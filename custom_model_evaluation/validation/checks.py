"""Protocol and score checks for the 1,418-step CuZrAl validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
from ase import units
from ase.io import read
from scipy.integrate import trapezoid

from .. import observables
from .._files import file_sha256
from ..comparison import SOURCE
from .legacy_md import NAME, SCRIPT, SYSTEM, V2, runner_source
from .legacy_scores import score_legacy


KEYS = ("rdf_error_pct", "vdos_error_pct")
SCORE_ATOL_PP = 1e-10  # percentage points, for scoring identical files only
PUBLIC_SHA256 = "eee7abccb29eeef7e949c975da4def8f800e156d473cb209faafb4b94803aeea"
META = json.loads((V2 / "data/ref-trajs/md_metadata.json").read_text())[SYSTEM]


def only_row(path, **match):
    with path.open(newline="") as stream:
        row, = (r for r in csv.DictReader(stream) if all(r[k] == v for k, v in match.items()))
    return row


def archived_scores():
    row = only_row(SOURCE / "timings_and_errors.csv", model="chgnet", system=SYSTEM)
    if int(row["natoms"]) != 150:
        raise ValueError("Unexpected archive entry for CuZrAl")
    return {k: float(row[k]) for k in KEYS}


def verify_inputs(root, device):
    manifest = json.loads((root / "cli/run.json").read_text())
    expected = dict(model=NAME, backend="ase", quick=False, accelerated=False,
                    device=device, loader_sha256=file_sha256(SCRIPT))
    if (any(manifest.get(k) != v for k, v in expected.items())
            or not manifest["loader"].endswith(":build_calculator")
            or list(manifest["systems"]) != [SYSTEM]):
        raise ValueError("Expected the full CHGNet ASE run using the original factory")
    cli = manifest["systems"][SYSTEM]
    ref = Path(cli["reference"])
    sha = file_sha256(ref)
    public = cli["metadata"].get("public_reference", False)
    if sha != (PUBLIC_SHA256 if public else META["reference_sha256"]) or (
            public and sha != cli["metadata"].get("public_sha256")):
        raise ValueError("Unverified CuZrAl reference digest")
    paper = root / "paper"
    original = json.loads((paper / "data/ref-trajs/md_metadata.json").read_text())[SYSTEM]
    if (Path(original["initfile_path"]).resolve() != ref.resolve()
            or any(cli["metadata"].get(k) != v or original.get(k) != v
                   for k, v in META.items() if k != "initfile_path")):
        raise ValueError("The two MD settings or reference inputs differ")
    if ((paper / "md_eager" / SCRIPT.name).read_text() != runner_source(device)
            or file_sha256(paper / "pt_water.py") != file_sha256(V2 / "pt_water.py")):
        raise ValueError("The staged runner differs from the expected V2 implementation")
    return ref


def fixed_predictions(root):
    """Compare raw predictions across fresh processes, not against absent DFT labels."""
    a, b = [json.loads((root / f"{mode}-predictions.json").read_text()) for mode in ("cli", "paper")]
    shared = ("checkpoint", "state_sha256", "precision", "device", "torch_threads")
    if (a.get("path") != "cli" or b.get("path") != "paper"
            or any(a[key] != b[key] for key in shared)):
        raise ValueError("Checkpoint, precision, device or thread count differs")
    frames = []
    for left, right in zip(a["results"], b["results"], strict=True):
        if left["frame"] != right["frame"]:
            raise ValueError("Mismatched fixed structures")
        for row in (left, right):
            force = np.asarray(row["forces_eV_A"])
            if force.shape != (150, 3) or not np.isfinite(force).all() or not np.isfinite(row["energy_eV"]):
                raise ValueError("Unexpected fixed-frame energy or force values")
        forces = np.asarray(left["forces_eV_A"]) - np.asarray(right["forces_eV_A"])
        frames.append(dict(frame=left["frame"],
                           abs_energy_difference_eV_atom=abs(left["energy_eV"] - right["energy_eV"]) / 150,
                           force_rms_difference_eV_A=float(np.sqrt(np.mean(forces**2))),
                           max_abs_force_difference_eV_A=float(np.max(np.abs(forces)))))
    if [f["frame"] for f in frames] != [0, 709, 1417]:
        raise ValueError("Expected first, interior and final configurations")
    return dict({key: a[key] for key in shared}, frames=frames)


def _states(path, atoms):
    timing = only_row(path.with_name(f"md_timing_{NAME}-ase.csv"))
    values = {"temperature_K": 1500, "time_step_fs": 1, "tau_fs": 40,
              "record_interval": 1, "seed": 42, "n_steps": 1418}
    if (timing["system"] != SYSTEM or timing["calculator"] != NAME + "-ase"
            or timing["thermostat"] != "Nose-Hoover" or not 0 < float(timing["seconds_per_step"]) < np.inf
            or any(float(timing[k]) != x for k, x in values.items())):
        raise ValueError(f"Invalid protocol or completion record for {path}")
    with h5py.File(path) as f:
        data = f["data"]
        np.testing.assert_array_equal(data["atomic_numbers"][:].ravel(), atoms.numbers)
        np.testing.assert_array_equal(data["masses"][:].ravel(), atoms.get_masses().astype("f4"))
        np.testing.assert_array_equal(data["pbc"][:].ravel(), atoms.pbc)
        xyz, vel, cell = (data[k][:] for k in ("positions", "velocities", "cell"))
        for k in ("positions", "velocities", "cell"):
            if f"steps/{k}" in f:
                np.testing.assert_array_equal(f[f"steps/{k}"][:].ravel(), np.arange(1419))
        if (xyz.shape != (1419, 150, 3) or vel.shape != xyz.shape or cell.shape != (1419, 3, 3)
                or not np.isfinite(xyz).all() or not np.isfinite(vel).all()):
            raise ValueError(f"Invalid states in {path}")
    np.testing.assert_array_equal(cell, np.broadcast_to(atoms.cell.array.T.astype("f4"), cell.shape))
    np.testing.assert_array_equal(xyz[0], atoms.positions.astype("f4"))
    masses = atoms.get_masses()
    # Independently reconstruct the ASE initial conditions rather than comparing only the files.
    normal = np.random.default_rng(42).standard_normal((150, 3))
    momenta = normal * np.sqrt(masses * units.kB * 1500)[:, None]
    initial = momenta / masses[:, None] * (1000 * units.fs)
    np.testing.assert_array_equal(vel[0], initial.astype("f4"))
    speeds = vel.astype(float) / (1000 * units.fs)
    temperature = np.einsum("i,fij,fij->f", masses, speeds, speeds) / (450 * units.kB)
    # Use the benchmark's 3(N-1) convention for its instability check only.
    audit_temperature = temperature * 450 / 447
    if audit_temperature[-1] > 15000 and np.mean(audit_temperature > 15000) >= .5:
        raise ValueError("Persistent extreme heating during MD")
    return xyz, vel, temperature


def compare_states(paths, ref, directory):
    atoms = read(ref, index=0)
    xyz, vel, tc = _states(paths["cli"], atoms)
    pos, velocity, tp = _states(paths["paper"], atoms)
    # This case has an orthorhombic, constant cell.
    np.testing.assert_allclose(atoms.cell.array, 13.22 * np.eye(3), rtol=0, atol=1e-8)
    delta = xyz.astype(float) - pos
    delta -= 13.22 * np.rint(delta / 13.22)
    distance = np.sqrt(np.mean(np.sum(delta**2, axis=2), axis=1))
    values = np.column_stack((np.arange(len(tc)), tc, tp, distance))
    np.savetxt(directory / "frames.csv", values, delimiter=",", comments="",
               header="step,cli_T_K,paper_T_K,position_rms_distance_A", fmt=["%d", "%.10g", "%.10g", "%.12g"])

    def first_difference(left, right):
        steps = np.flatnonzero(np.any(left != right, axis=(1, 2)))
        return int(steps[0]) if len(steps) else None

    return dict(saved=len(tc), matched=META["n_frames"], initial_temperature_K=float(tc[0]),
                first_position_difference_step=first_difference(xyz, pos),
                first_velocity_difference_step=first_difference(vel, velocity),
                final_rms_distance_A=float(distance[-1]),
                mean_temperature_K={"cli": float(tc.mean()), "paper": float(tp.mean())},
                max_temperature_K={"cli": float(tc.max()), "paper": float(tp.max())})


def compare_scores(current, legacy, curves):
    """Neither archived scores nor separate MD runs enter the numerical tolerance."""
    diff = {k: abs(current[k] - legacy[k]) for k in KEYS}
    valid = all(0 <= d[k] <= 100 for d in (current, legacy) for k in KEYS)
    return dict(current=current, legacy=legacy, abs_difference_pp=diff,
                identical_curves=curves, passed=valid and max(diff.values()) <= SCORE_ATOL_PP
                and len(curves) == 4 and all(curves.values()))


def curve_scores(directory):
    """Recompute both errors from the printed curves without calling paper kernels."""
    def pair(metric, xcol, shape):
        a, b = [np.loadtxt(directory / f"{metric}_{role}.csv", delimiter=",", skiprows=1)
                for role in ("reference", "model")]
        for table in (a, b):
            if (table.shape != shape or not np.isfinite(table).all()
                    or not np.all(np.diff(table[:, xcol]) > 0)):
                raise ValueError(f"Invalid {metric} curve")
        # This NVT case has a shared grid, so neither score requires interpolation.
        np.testing.assert_array_equal(a[:, xcol], b[:, xcol])
        return a[:, xcol], a[:, -1], b[:, -1]

    _, g, predicted = pair("rdf", 0, (500, 2))
    denominator = np.linalg.norm(g - 1, 1)
    if not denominator:
        raise ValueError("Reference RDF has no structure")
    rdf = min(1.0, np.linalg.norm(g - predicted, 1) / denominator)
    energy, spectrum, model = pair("vdos", 1, (2049, 4))
    for y in (spectrum, model):
        np.testing.assert_allclose(trapezoid(y, energy), 1., atol=1e-12, rtol=0)
    vdos = 0.5 * trapezoid(abs(spectrum - model), energy)
    return dict(rdf_error_pct=float(100 * rdf), vdos_error_pct=float(100 * vdos))


def score_both(root, mode, path, ref, directory):
    stage = directory / mode
    original = score_legacy(path, ref, stage / "v2")
    new = stage / "current"
    new.mkdir()
    current = {**observables.rdf(ref, path, META, new), **observables.vdos(ref, path, META, new)}
    for role in ("reference", "model"):
        signature = json.loads((new / f"vdos_{role}.csv.json").read_text())["signature"]
        expected = dict(weighting="mass", window="periodic-Hann", timestep_fs=1.,
                        sample_shape=[1418, 150, 3], velocity_frames=1416)
        welch = dict(estimator="welch", n_fft=4096, n_segments=4, noverlap=283, nperseg=566)
        if (any(signature[k] != v for k, v in expected.items())
                or any(signature["spectral_settings"][k] != v for k, v in welch.items())):
            raise ValueError(f"Unexpected {role} VDOS protocol")
    curves = {}
    for metric, family in (("rdf", "rdfs"), ("vdos", "vdos")):
        old = stage / "v2" / family / "mlip-trajs-ase" / f"{metric}_same_simulation_length_saved"
        for role, folder in (("reference", "reference"), ("model", "mlip/*")):
            archived, = old.glob(f"{folder}/{SYSTEM}.csv")
            key = f"{metric}_{role}"
            curves[key] = (new / f"{key}.csv").read_bytes() == archived.read_bytes()
    result = compare_scores(current, original, curves)
    if mode == "cli":
        # Verify that rescoring reproduces the actual command's original deliverables too.
        raw = only_row(root / "cli/per_system_metrics.csv", system=SYSTEM)
        if raw["status"] != "ok" or raw["model"] != NAME or int(raw["n_frames"]) != 1419:
            raise ValueError("The CLI did not produce a complete CHGNet result")
        saved = root / "cli/metrics" / SYSTEM
        match = {k: (new / f"{k}.csv").read_bytes() == (saved / f"{k}.csv").read_bytes()
                 for k in curves}
        recorded = compare_scores(current, {k: float(raw[k]) for k in KEYS}, match)
        result["cli_output"] = recorded
        result["passed"] &= recorded["passed"]
    reconstructed = curve_scores(new)
    diff = {k: abs(reconstructed[k] - current[k]) for k in KEYS}
    result.update(from_curves=reconstructed, curve_difference_pp=diff,
                  passed=result["passed"] and max(diff.values()) <= SCORE_ATOL_PP)
    return result
