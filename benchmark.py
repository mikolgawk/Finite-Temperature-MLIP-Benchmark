# /// script
# requires-python = ">=3.12"
# dependencies = ["ase==3.27.0", "numpy>=1.26", "h5py>=3.11", "pandas>=2.2", "scipy>=1.13", "mdtraj>=1.10", "matplotlib>=3.8"]
# ///
"""Run a built-in or custom potential with the Dyna-Mat benchmark."""

from custom_model_evaluation.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
