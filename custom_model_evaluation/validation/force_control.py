"""Short MD control. Reuse each V2 CHGNet force evaluation at its exact coordinates."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from ..md_eager import _ase_runner
from .legacy_md import NAME, SYSTEM, V2


class Replay(Calculator):
    """Reject any change in geometry rather than using the wrong stored force."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, snapshots):
        super().__init__()
        self.snapshots = snapshots
        self.seen = set()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        key = atoms.positions.tobytes()
        if key not in self.snapshots:
            raise ValueError("CLI reached coordinates absent from the V2 force trace")
        energy, forces = self.snapshots[key]
        self.seen.add(key)
        self.results = {"energy": energy, "forces": forces.copy()}


def control(reference, device, steps=10):
    from paper_v2_configs.md_eager import md_chgnet_force_only as paper

    metadata = V2 / "data/ref-trajs/md_metadata.json"
    meta = json.loads(metadata.read_text())[SYSTEM]
    atoms = read(reference, index=0)
    paper.apply_reference_settings(atoms, SYSTEM, meta)
    atoms.calc = paper.build_calculator(device)
    rng = np.random.default_rng(paper.SEED)
    MaxwellBoltzmannDistribution(atoms, temperature_K=meta["temperature"], rng=rng)
    nvt = paper.make_integrator(atoms, meta["thermostat_type"], meta["temperature"],
                                meta["timestep"], meta["thermostat_coupling_constant"], rng)
    snapshots = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        original = root / "original.h5"
        writer = paper.TorchSimHDF5Writer(original, atoms)

        def capture():
            snapshots[atoms.positions.tobytes()] = (float(atoms.get_potential_energy()), atoms.get_forces())
            writer.write(nvt.nsteps)

        try:
            atoms.get_potential_energy()
            atoms.get_forces()
            nvt.attach(capture, interval=1)
            nvt.run(steps)
        finally:
            writer.close()

        replay = Replay(snapshots)
        args = Namespace(model_name=NAME, output_root=root, max_steps=steps, force=False,
                         device="cpu", engine_label="ase+replay")
        _ase_runner.run_system(name=SYSTEM, meta=meta, calculator=replay, args=args, init_file=reference,
                               metadata_file=metadata, ref_root=reference.parent.parent)
        current = root / SYSTEM / f"nvt_{NAME}-ase.h5"
        if len(replay.seen) != steps + 1:
            raise ValueError("Incomplete force replay")
        with h5py.File(original) as old, h5py.File(current) as new:
            for key in ("positions", "velocities", "cell", "atomic_numbers", "masses", "pbc"):
                np.testing.assert_array_equal(old["data"][key][:], new["data"][key][:], err_msg=key)
    return dict(steps=steps, exact_geometries=len(replay.seen), identical_saved_arrays=True)


if __name__ == "__main__":
    import sys

    result = control(Path(sys.argv[1]).resolve(), sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")
