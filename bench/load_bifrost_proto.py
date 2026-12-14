"""Cache the inputs of a Bifrost snapshot read with bifrost-proto (F-ordered, public frame:
z upwards, Mm, km/s, cgs densities), plus the AIA 171 emissivity computed by bifrost-proto
for cross-validation.

    python bench/load_bifrost_proto.py FDIR BASENAME SNAP OUTDIR [ZMIN_Mm]
"""

import os
import sys

import numpy as np
from bifrost_proto import BifrostData


def main(fdir, basename, snap, outdir, zmin=0.0):
    os.makedirs(outdir, exist_ok=True)
    dd = BifrostData(basename, fdir=fdir)
    snap = int(snap)
    zsel = slice(float(zmin), None)
    z = np.asarray(dd.get_z(z=zsel), dtype=np.float64)
    x = np.asarray(dd.get_x(), dtype=np.float64)
    for name, var, kw in (
        ("tg", "tg", {}),
        ("ne", "ne", {}),
        ("nh", "nh", {}),
        ("uz", "u_z", {"centered": True}),
        ("ux", "u_x", {"centered": True}),
        ("aia171", "aia171", {}),
    ):
        a = dd.get_var(var, snap, z=zsel, **kw)
        a = np.asarray(a, dtype=np.float32)
        print(name, a.shape, "F" if a.flags.f_contiguous else "C", float(np.nanmin(a)), float(np.nanmax(a)))
        np.save(os.path.join(outdir, name + ".npy"), a)
        del a
    np.savez(os.path.join(outdir, "grid.npz"), x=x, z=z)
    print("z range [Mm]", z[0], z[-1], "n", z.size)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], float(a[4]) if len(a) > 4 else 0.0)
