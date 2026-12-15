import numpy as np

import thinsynthesis as ts
from thinsynthesis.constants import AMU_G, K_B_CGS

M_U = 55.845
G0 = 1.0e-26
NLOS = 64
DZ_MM = 0.1  # 100 km cells
LOS_AXIS = {"x": 0, "y": 1, "z": 2}


def sigma_th2(T, m_u=M_U):
    return K_B_CGS * np.asarray(T, dtype=np.float64) / (m_u * AMU_G) / 1e10  # km2/s2


def const_line(**kw):
    lT = np.arange(4.0, 8.0 + 1e-9, 0.05)
    ln = np.arange(5.0, 14.0 + 1e-9, 0.1)
    return ts.Response.line(lT, np.full((ln.size, lT.size), G0), ln, m_u=M_U, **kw)


def box(los, T_col, ne_pix, u0, n2=(3, 2), order="C", nh_factor=0.85):
    """3D fields with LOS along `los`; T varies along the LOS only, n_e per pixel."""
    nl = np.size(T_col)
    shp = tuple(n2) + (nl,)
    T = np.broadcast_to(np.asarray(T_col, dtype=np.float64), shp)
    ne = np.broadcast_to(
        np.reshape(np.asarray(ne_pix, dtype=np.float64), n2 + (1,)) if np.ndim(ne_pix) else float(ne_pix), shp
    )
    v = np.full(shp, u0)
    ax = LOS_AXIS[los]

    def mv(a):
        return np.require(np.moveaxis(a, -1, ax).astype(np.float32), requirements=order)

    T, ne, v = mv(T), mv(ne), mv(v)
    nh = np.require((np.float32(nh_factor) * ne).astype(np.float32), requirements=order)
    return T, ne, nh, v


def zcoord(n=NLOS, decreasing=False):
    z = np.arange(n) * DZ_MM
    return z[::-1].copy() if decreasing else z


def M0_iso(ne, n=NLOS, nh_factor=0.85, G=G0):
    return nh_factor * np.asarray(ne, dtype=np.float64) ** 2 * G * n * DZ_MM * 1e8
