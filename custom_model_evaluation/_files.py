"""File identity checks shared by the CLI, reference importer and validation."""

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash checkpoints and trajectories without reading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
