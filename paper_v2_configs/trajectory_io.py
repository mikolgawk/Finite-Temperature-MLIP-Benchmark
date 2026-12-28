"""Shared readers for ASE and TorchSim trajectories."""


def read_pbc(dataset, n_frames=None):
    """Read fixed or per-frame periodic boundary flags, preserving the stored values."""
    import h5py
    import numpy as np

    limit = None if dataset.ndim == 1 else n_frames
    kind = dataset.id.get_type()
    if kind.get_class() != h5py.h5t.BITFIELD or kind.get_size() != 1:
        return dataset[:limit]

    # PyTables writes one-bit booleans in single bytes. HDF5 2.0 cannot
    # convert them to integers, so use the file's bitfield type in memory.
    flags = np.empty(dataset.shape, dtype=np.uint8)
    dataset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, flags, mtype=kind)
    return flags[:limit]
