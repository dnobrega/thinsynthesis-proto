"""Slow, independent pure-Python reference of the synthesis (no Numba, no shared code
except Response axes/table). Used to cross-check the kernel on random boxes."""

import math

import numpy as np

from thinsynthesis.constants import AMU_G, K_B_CGS, LENGTH_UNITS


def ref_response(R, T, ne):
    lT = np.asarray(R._lt[0])
    tab = R._tab
    x = math.log10(T)
    if x < lT[0] - 1e-4 * (lT[1] - lT[0]) or x > lT[-1] + 1e-4 * (lT[-1] - lT[-2]):
        if R.T_outside == "zero":
            return 0.0
    x = min(max(x, lT[0]), lT[-1])
    rT = np.array([np.interp(x, lT, tab[j]) for j in range(tab.shape[0])])
    if tab.shape[0] == 1:
        return float(rT[0])
    ln = np.asarray(R._ln[0])
    y = math.log10(ne)
    if (y < ln[0] or y > ln[-1]) and R.ne_outside == "zero":
        return 0.0
    return float(np.interp(min(max(y, ln[0]), ln[-1]), ln, rT))


def ref_column(R, Tc, nec, nhc, vc, z, dl, *, periodic, refine, dlogT, nsub_max, xi=0.0, side=1, unit="Mm"):
    """Return (M0, M1, M2, samples) for one column. samples: list of (A, mu, sigma, z, w)."""
    n = len(Tc)
    ucm = LENGTH_UNITS[unit]
    lo, hi = R.logT_band(1e-3)
    nsub = [1] * n
    if refine:
        pairs = range(n) if periodic else range(n - 1)
        for k in pairs:
            kn = (k + 1) % n
            a, b = math.log10(Tc[k]), math.log10(Tc[kn])
            jump = abs(b - a)
            if jump > dlogT and min(a, b) <= hi and max(a, b) >= lo:
                m = min(nsub_max, math.ceil(jump / dlogT))
                nsub[k] = max(nsub[k], m)
                nsub[kn] = max(nsub[kn], m)
    a_th = K_B_CGS / (R.m_u * AMU_G) / 1e10 if R.m_u else 0.0
    dirn = 1 if z[-1] > z[0] else -1
    samples = []
    for k in range(n):
        nk = nsub[k]
        for s in range(nk):
            a = (s + 0.5) / nk - 0.5
            off = a * dl[k]
            kn, f = k, 0.0
            if nk > 1:
                if a < 0 and (k > 0 or periodic):
                    kn = k - 1 if k > 0 else n - 1
                    d = abs(z[k] - z[kn]) if k > 0 else 0.5 * (dl[k] + dl[kn])
                    f = min(-off / d, 1.0)
                elif a > 0 and (k < n - 1 or periodic):
                    kn = k + 1 if k < n - 1 else 0
                    d = abs(z[kn] - z[k]) if k < n - 1 else 0.5 * (dl[k] + dl[kn])
                    f = min(off / d, 1.0)
            loglin = lambda q: math.exp((1 - f) * math.log(q[k]) + f * math.log(q[kn]))
            T, ne, nh = loglin(Tc), loglin(nec), loglin(nhc)
            v = -side * ((1 - f) * vc[k] + f * vc[kn])
            w = dl[k] / nk
            A = ne * nh * ref_response(R, T, ne) * w * ucm
            samples.append((A, v, math.sqrt(a_th * T + xi**2), z[k] + dirn * off, w))
    S = np.array(samples)
    M0 = S[:, 0].sum()
    M1 = (S[:, 0] * S[:, 1]).sum() / M0
    M2 = math.sqrt((S[:, 0] * (S[:, 2] ** 2 + S[:, 1] ** 2)).sum() / M0 - M1**2)
    return M0, M1, M2, S
