"""Lossless float32 storage of synthesis results."""

import numpy as np


def save_hdf5(path, result, level=4):
    """Write a SynthesisResult to HDF5 (float32, shuffle + Zstd if hdf5plugin is available,
    gzip otherwise). Arrays keep their logical shape; metadata go to attributes."""
    import h5py

    try:
        import hdf5plugin

        comp = dict(**hdf5plugin.Zstd(clevel=level))
    except ImportError:
        comp = {"compression": "gzip", "compression_opts": level, "shuffle": True}
    d = result.to_dict()
    info = d.pop("info", {})
    with h5py.File(path, "w") as f:
        for k, a in d.items():
            a = np.asarray(a)
            f.create_dataset(k, data=a, **(comp if a.ndim >= 2 else {}))
        for k, val in info.items():
            if val is not None:
                f.attrs[k] = val
