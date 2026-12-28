"""Small reference-free integration test shared by the CLI and ASE example."""

import json

from ase.build import bulk
from ase.io import write

SYSTEM = "demo-Ag"
STEPS = 10


def prepare_input(directory):
    """Keep demo metadata and structures separate from the benchmark inputs."""
    structure = directory / SYSTEM / "traj.extxyz"
    structure.parent.mkdir()
    atoms = bulk("Ag", "fcc", a=4.09, cubic=True).repeat((2, 2, 2))
    write(structure, atoms)
    metadata = directory / "md_metadata.json"
    settings = {
        "initfile_path": str(structure),
        "temperature": 600,
        "timestep": 1.0,
        "trajectory_length_ps": STEPS / 1000,
        "thermostat_type": "Nose-Hoover",
        "thermostat_coupling_constant": 40.0,
        "position_print_stride": 1,
        "energy_print_stride": 1,
    }
    metadata.write_text(json.dumps({SYSTEM: settings}, indent=2) + "\n")
    return metadata, len(atoms)
