"""Slow, independent pure-Python reference of the synthesis (no Numba, no shared code
except Response axes/table). Used to cross-check the kernel on random boxes."""

import math

import numpy as np

from thinsynthesis.constants import AMU_G, K_B_CGS, LENGTH_UNITS


def ref_response(R, T, ne):
    lT = np.asarray(R._lt[0])
    tab = R._tab
    x = math.log10(T)
    outside = x < lT[0] - 1e-4 * (lT[1] - lT[0]) or x > lT[-1] + 1e-4 * (lT[-1] - lT[-2])
    if outside and R.T_outside == "zero":
        return 0.0
    x = min(max(x, lT[0]), lT[-1])
    rT = np.array([np.interp(x, lT, tab[j]) for j in range(tab.shape[0])])
    if tab.shape[0] == 1:
        return float(rT[0])
    ln = np.asarray(R._ln[0])
    y = math.log10(ne)
    outside = y < ln[0] - 1e-4 * (ln[1] - ln[0]) or y > ln[-1] + 1e-4 * (ln[-1] - ln[-2])
    if outside and R.ne_outside == "zero":
        return 0.0
    return float(np.interp(min(max(y, ln[0]), ln[-1]), ln, rT))


def ref_faces(z, dl=None):
    """Faces (fa, fb) of every cell: centre +- dl/2 if dl is given, else midpoints."""
    z = np.asarray(z, dtype=float)
    dirn = 1 if z[-1] > z[0] else -1
    if dl is not None:
        return z - 0.5 * dirn * np.asarray(dl), z + 0.5 * dirn * np.asarray(dl)
    mid = 0.5 * (z[1:] + z[:-1])
    fc = np.concatenate(([2 * z[0] - mid[0]], mid, [2 * z[-1] - mid[-1]]))
    return fc[:-1], fc[1:]


def ref_column(
    R,
    Tc,
    nec,
    nhc,
    vc,
    z,
    dl,
    *,
    periodic,
    refine,
    dlogT,
    nsub_max,
    xi=0.0,
    side=1,
    unit="Mm",
    faces=None,
    absorbers=(),
    conserve_density=False,
):
    """Return (M0, M1, M2, samples, tau) for one column. samples: list of (A, mu, sigma, z, w).

    Cells span (fa, fb) = faces if given, else centre +- dl/2. A whole cell uses its own
    values; sub-cells interpolate from the centre towards the neighbour on their side.
    absorbers: list of (n_column, sigma); alpha = sum sigma n. In a refined cell each
    absorber (and n_e, n_H if conserve_density) takes a slope-limited linear profile whose
    mean over the sub-cells is the cell value. Contributions are attenuated towards the observer."""
    n = len(Tc)
    fa, fb = faces if faces is not None else ref_faces(z, dl)
    width = np.abs(fb - fa)
    wrap = abs(fb[-1] - z[-1]) + abs(z[0] - fa[0])  # centre-to-centre across the periodic boundary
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
    dtaus = []
    geo_k = {}
    for k in range(n):
        nk = nsub[k]
        geo = []
        for s in range(nk):
            pc = fa[k] + (fb[k] - fa[k]) * (s + 0.5) / nk
            off = (pc - z[k]) * dirn
            kn, f = k, 0.0
            if nk > 1:
                if off < 0 and (k > 0 or periodic):
                    kn = k - 1 if k > 0 else n - 1
                    d = abs(z[k] - z[kn]) if k > 0 else wrap
                    f = min(-off / d, 1.0)
                elif off > 0 and (k < n - 1 or periodic):
                    kn = k + 1 if k < n - 1 else 0
                    d = abs(z[kn] - z[k]) if k < n - 1 else wrap
                    f = min(off / d, 1.0)
            geo.append((pc, kn, f))
        geo_k[k] = geo

        def shape(q, k=k, geo=geo):
            return [
                q[k]
                if f == 0
                else math.exp((1 - f) * math.log(max(q[k], 1e-300)) + f * math.log(max(q[kn], 1e-300)))
                for _, kn, f in geo
            ]

        def conserved(q, k=k, nk=nk):
            """Slope-limited linear profile about the geometric centre (minmod of the
            one-sided slopes, face values within the neighbouring cells)."""
            has_m, has_p = k > 0 or periodic, k < n - 1 or periodic
            xg = 0.5 * (fa[k] + fb[k])
            h = 0.5 * abs(fb[k] - fa[k])
            sl = 0.0
            if has_m and has_p:
                km, kp = (k - 1) % n, (k + 1) % n
                d_m = abs(z[k] - z[km]) if k > 0 else wrap
                d_p = abs(z[kp] - z[k]) if k < n - 1 else wrap
                dm, dp = q[k] - q[km], q[kp] - q[k]
                if dm * dp > 0:
                    sl = math.copysign(min(abs(dm) / d_m, abs(dp) / d_p, abs(dm) / h, abs(dp) / h), dp)
            return [q[k] + sl * (pc - xg) * dirn for pc, _, _ in geo_k[k]]

        Ts = shape(Tc)
        nes = conserved(nec) if conserve_density else shape(nec)
        nhs = conserved(nhc) if conserve_density else shape(nhc)
        als = [0.0] * nk
        for col, sig in absorbers:
            for s, x in enumerate(conserved(col)):
                als[s] += sig * x
        for s, (pc, kn, f) in enumerate(geo):
            v = -side * ((1 - f) * vc[k] + f * vc[kn])
            w = width[k] / nk
            A = nes[s] * nhs[s] * ref_response(R, Ts[s], nes[s]) * w * ucm
            samples.append([A, v, math.sqrt(a_th * Ts[s] + xi**2), pc, w])
            dtaus.append(als[s] * w * ucm)
    order = range(len(samples)) if side * dirn < 0 else range(len(samples) - 1, -1, -1)  # from the observer
    tau = 0.0
    for q in order:
        dt = dtaus[q]
        samples[q][0] *= math.exp(-tau) * (-math.expm1(-dt) / dt if dt > 0 else 1.0)
        tau += dt
    S = np.array(samples)
    M0 = S[:, 0].sum()
    M1 = (S[:, 0] * S[:, 1]).sum() / M0
    M2 = math.sqrt((S[:, 0] * (S[:, 2] ** 2 + S[:, 1] ** 2)).sum() / M0 - M1**2)
    return M0, M1, M2, S, tau
