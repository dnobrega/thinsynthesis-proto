"""Numba kernels.

All 3D inputs arrive as *views* permuted to (row, other, los). Any memory layout works
(C, F or strided); the driver picks `row` as the transverse axis with the largest
stride and tells the kernel which of (other, los) is the faster one, so every gather
and scatter runs along contiguous memory.

fastmath is used without the no-NaN / no-Inf assumptions, so log10(0) = -inf and NaN
inputs fail the range tests instead of being optimised away.
"""

import math

import numpy as np
from numba import njit, prange

FM = {"nsz", "arcp", "contract", "afn", "reassoc"}
TINY = 1e-300
LN10 = math.log(10.0)
INV_LN10 = 1.0 / LN10
SQRT2PI = math.sqrt(2.0 * math.pi)
INV_SQRT2 = 1.0 / math.sqrt(2.0)
EDGE_TOL = 1e-4  # fraction of a table cell accepted beyond the axis ends (rounding)

W_NE_NH, W_NE2, W_NE, W_NH, W_NONE = 0, 1, 2, 3, 4


# ----------------------------------------------------------------------------- table
@njit(fastmath=FM, cache=True)
def _locate(x, axis, uniform, x0, inv_d, mode):
    """Index i and weight w with axis[i] <= x <= axis[i+1]. ok=False -> outside ('zero')."""
    n = axis.size
    if n == 1:
        return 0, 0.0, True
    if uniform:
        f = (x - x0) * inv_d
        if not (f >= -EDGE_TOL and f <= n - 1 + EDGE_TOL):  # also catches NaN
            if mode == 0 or not (f == f):
                return 0, 0.0, False
        f = min(max(f, 0.0), n - 1.0)
        i = min(int(f), n - 2)
        return i, f - i, True
    # non-uniform: binary search
    lo_tol = axis[0] - EDGE_TOL * (axis[1] - axis[0])
    hi_tol = axis[n - 1] + EDGE_TOL * (axis[n - 1] - axis[n - 2])
    if not (x >= lo_tol and x <= hi_tol):
        if mode == 0 or not (x == x):
            return 0, 0.0, False
    if x <= axis[0]:
        return 0, 0.0, True
    if x >= axis[n - 1]:
        return n - 2, 1.0, True
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if axis[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo, (x - axis[lo]) / (axis[lo + 1] - axis[lo]), True


@njit(fastmath=FM, cache=True)
def _response(lT, lne, tab, at, ut, t0, it, an, un, n0, inn, mT, mN):
    """Bilinear R(log ne, log T)."""
    i, wt, ok = _locate(lT, at, ut, t0, it, mT)
    if not ok:
        return 0.0
    if tab.shape[0] == 1:
        return (1.0 - wt) * tab[0, i] + wt * tab[0, i + 1]
    j, wn, ok = _locate(lne, an, un, n0, inn, mN)
    if not ok:
        return 0.0
    return (
        (1.0 - wn) * (1.0 - wt) * tab[j, i]
        + wn * (1.0 - wt) * tab[j + 1, i]
        + (1.0 - wn) * wt * tab[j, i + 1]
        + wn * wt * tab[j + 1, i + 1]
    )


@njit(parallel=True, fastmath=FM, cache=True, nogil=True)
def eval_response(lT, lne, tab, at, ut, t0, it, an, un, n0, inn, mT, mN, out):
    for p in prange(lT.size):
        out[p] = _response(lT[p], lne[p], tab, at, ut, t0, it, an, un, n0, inn, mT, mN)


# ----------------------------------------------------------------------------- velocity range
@njit(parallel=True, fastmath=FM, cache=True, nogil=True)
def velocity_range(T, V, vsign, lTlo, lThi, a_th, beta, K, periodic, out_min, out_max):
    """Per-row Doppler extent of cells whose T (or a neighbour's) lies in the response band."""
    n1, n2, nlos = T.shape
    Thi = 10.0**lThi
    for i in prange(n1):
        vmn = np.inf
        vmx = -np.inf
        for j in range(n2):
            for k in range(nlos):
                km = k - 1 if k > 0 else (nlos - 1 if periodic else k)
                kp = k + 1 if k < nlos - 1 else (0 if periodic else k)
                Ta = T[i, j, km]
                Tb = T[i, j, k]
                Tc = T[i, j, kp]
                tmax = max(Ta, max(Tb, Tc))
                tmin = min(Ta, min(Tb, Tc))
                if not (tmax > 0.0):
                    continue
                if math.log10(max(tmin, TINY)) > lThi or math.log10(tmax) < lTlo:
                    continue
                s = K * math.sqrt(a_th * min(tmax, Thi) + beta)
                va = vsign * V[i, j, km]
                vb = vsign * V[i, j, k]
                vc = vsign * V[i, j, kp]
                vmn = min(vmn, min(va, min(vb, vc)) - s)
                vmx = max(vmx, max(va, max(vb, vc)) + s)
        out_min[i] = vmn
        out_max[i] = vmx


# ----------------------------------------------------------------------------- main kernel
@njit(fastmath=FM, cache=True)
def _gather(src, i, j0, nb, buf, inner_los):
    """Copy src[i, j0:j0+nb, :] into buf[:nb] walking the contiguous axis innermost."""
    nlos = buf.shape[1]
    if inner_los:
        for jj in range(nb):
            for k in range(nlos):
                buf[jj, k] = src[i, j0 + jj, k]
    else:
        for k in range(nlos):
            for jj in range(nb):
                buf[jj, k] = src[i, j0 + jj, k]


@njit(parallel=True, fastmath=FM, cache=True, nogil=True)
def synth_kernel(
    T,
    NE,
    NH,
    V,
    AL,  # (n1, n2, nlos) views; NH/V/AL may be dummies
    has_nh,
    has_v,
    has_al,
    nh_scale,
    wmode,
    ll,
    dl_u,
    ucm,
    dist_next,
    dirn,
    periodic,
    vsign,
    inner_los,
    obs_rev,
    do_refine,
    dlogT_ref,
    nsub_max,
    lTlo,
    lThi,
    tab,
    at,
    ut,
    t0,
    it,
    an,
    un,
    n0,
    inn,
    mT,
    mN,
    a_th,
    beta,
    do_cube,
    v0,
    dv,
    K,
    bin_profile,
    cut_rel,
    cube_v_inner,
    do_metrics,
    use_band,
    z1,
    z2,
    q_lo,
    q_hi,
    I_cube,
    M0o,
    M1o,
    M2o,
    zpk,
    zew,
    plo,
    phi,
    frc,
    tau_o,
    nthreads,
):
    n1, n2, nlos = T.shape
    nv = I_cube.shape[2]
    nsmax = nlos * nsub_max if do_refine else nlos

    # Work units are tiles of JB columns of one row; each parallel chunk allocates its
    # scratch once (~0.5 MB for 64 x 500 cells) and walks units c, c+nchunk, ...
    JB = 64
    nt = (n2 + JB - 1) // JB
    nunits = n1 * nt
    nchunk = min(nunits, 4 * nthreads)
    for c in prange(nchunk):
        bT = np.empty((JB, nlos), dtype=T.dtype)
        bne = np.empty((JB, nlos), dtype=NE.dtype)
        bnh = np.empty((JB, nlos) if has_nh else (1, 1), dtype=NH.dtype)
        bv = np.empty((JB, nlos) if has_v else (1, 1), dtype=V.dtype)
        bal = np.empty((JB, nlos) if has_al else (1, 1), dtype=AL.dtype)
        lnT = np.empty(nlos)
        lne = np.empty(nlos)
        lnh = np.empty(nlos)
        lal = np.empty(nlos)
        nsub = np.ones(nlos, dtype=np.int64)
        sA = np.empty(nsmax)
        smu = np.empty(nsmax)
        ssg = np.empty(nsmax)
        sz = np.empty(nsmax)
        sw = np.empty(nsmax)
        sdt = np.empty(nsmax)
        spec = np.empty(nv if do_cube else 1)
        blk = np.empty((JB, nv) if do_cube else (1, 1), dtype=np.float32)

        for u in range(c, nunits, nchunk):
            i = u // nt
            j0 = (u % nt) * JB
            nb = min(JB, n2 - j0)
            _gather(T, i, j0, nb, bT, inner_los)
            _gather(NE, i, j0, nb, bne, inner_los)
            if has_nh:
                _gather(NH, i, j0, nb, bnh, inner_los)
            if has_v:
                _gather(V, i, j0, nb, bv, inner_los)
            if has_al:
                _gather(AL, i, j0, nb, bal, inner_los)

            for jj in range(nb):
                j = j0 + jj
                for k in range(nlos):
                    lnT[k] = math.log(max(bT[jj, k], TINY))
                    lne[k] = math.log(max(bne[jj, k], TINY))
                    lnh[k] = math.log(max(bnh[jj, k] * nh_scale, TINY)) if has_nh else 0.0
                    lal[k] = math.log(max(bal[jj, k], TINY)) if has_al else 0.0

                # ---- adaptive refinement: resolve jumps in log T larger than dlogT_ref
                for k in range(nlos):
                    nsub[k] = 1
                if do_refine:
                    npair = nlos if periodic else nlos - 1
                    for k in range(npair):
                        kn = k + 1 if k + 1 < nlos else 0
                        a10 = lnT[k] * INV_LN10
                        b10 = lnT[kn] * INV_LN10
                        jump = abs(b10 - a10)
                        if jump > dlogT_ref and min(a10, b10) <= lThi and max(a10, b10) >= lTlo:
                            m = min(nsub_max, int(math.ceil(jump / dlogT_ref)))
                            if m > nsub[k]:
                                nsub[k] = m
                            if m > nsub[kn]:
                                nsub[kn] = m

                # ---- samples (cell-centred; sub-cells interpolate towards the neighbour)
                ns = 0
                for k in range(nlos):
                    nk = nsub[k]
                    km = k - 1
                    kp = k + 1
                    has_m = km >= 0
                    has_p = kp < nlos
                    if not has_m and periodic:
                        km = nlos - 1
                        has_m = True
                    if not has_p and periodic:
                        kp = 0
                        has_p = True
                    dist_m = dist_next[km] if has_m else 1.0
                    dist_p = dist_next[k] if has_p else 1.0
                    for s in range(nk):
                        a = (s + 0.5) / nk - 0.5
                        off = a * dl_u[k]
                        f = 0.0
                        kn = k
                        if nk > 1:
                            if a < 0.0 and has_m:
                                f = min(-off / dist_m, 1.0)
                                kn = km
                            elif a > 0.0 and has_p:
                                f = min(off / dist_p, 1.0)
                                kn = kp
                        g = 1.0 - f
                        xT = g * lnT[k] + f * lnT[kn]
                        xne = g * lne[k] + f * lne[kn]
                        wu = dl_u[k] / nk
                        w = wu * ucm
                        R = _response(
                            xT * INV_LN10, xne * INV_LN10, tab, at, ut, t0, it, an, un, n0, inn, mT, mN
                        )
                        if wmode == W_NE_NH:
                            W = math.exp(xne + g * lnh[k] + f * lnh[kn])
                        elif wmode == W_NE2:
                            W = math.exp(2.0 * xne)
                        elif wmode == W_NE:
                            W = math.exp(xne)
                        elif wmode == W_NH:
                            W = math.exp(g * lnh[k] + f * lnh[kn])
                        else:
                            W = 1.0
                        sA[ns] = W * R * w
                        smu[ns] = vsign * (g * bv[jj, k] + f * bv[jj, kn]) if has_v else 0.0
                        ssg[ns] = math.sqrt(a_th * math.exp(xT) + beta)
                        sz[ns] = ll[k] + dirn * off
                        sw[ns] = wu
                        sdt[ns] = math.exp(g * lal[k] + f * lal[kn]) * w if has_al else 0.0
                        ns += 1

                # ---- grey continuum absorption towards the observer (exact per sample)
                if has_al:
                    tau = 0.0
                    for q in range(ns):
                        s = ns - 1 - q if obs_rev else q
                        dt = sdt[s]
                        if dt > 1e-6:
                            att = (1.0 - math.exp(-dt)) / dt
                        else:
                            att = 1.0 - 0.5 * dt
                        sA[s] *= math.exp(-tau) * att
                        tau += dt
                    tau_o[i, j] = tau

                # ---- analytic moments
                S0 = 0.0
                S1 = 0.0
                S2 = 0.0
                Amax = 0.0
                for s in range(ns):
                    A = sA[s]
                    if not (A > 0.0):
                        continue
                    S0 += A
                    S1 += A * smu[s]
                    S2 += A * (ssg[s] * ssg[s] + smu[s] * smu[s])
                    Amax = max(Amax, A)
                M0o[i, j] = S0
                if S0 > 0.0:
                    m1 = S1 / S0
                    M1o[i, j] = m1
                    M2o[i, j] = math.sqrt(max(S2 / S0 - m1 * m1, 0.0))
                else:
                    M1o[i, j] = np.nan
                    M2o[i, j] = np.nan

                # ---- spectrum
                if do_cube:
                    for iv in range(nv):
                        spec[iv] = 0.0
                    cut = cut_rel * Amax
                    for s in range(ns):
                        A = sA[s]
                        if not (A > cut) or not (A > 0.0):
                            continue
                        mu = smu[s]
                        sg = ssg[s]
                        if bin_profile:
                            ib0 = max(0, int(math.floor((mu - K * sg - v0) / dv + 0.5)))
                            ib1 = min(nv, int(math.ceil((mu + K * sg - v0) / dv + 0.5)))
                            if ib0 >= ib1:
                                continue
                            inv = INV_SQRT2 / sg
                            Ab = 0.5 * A / dv
                            ep = math.erf((v0 + (ib0 - 0.5) * dv - mu) * inv)
                            for iv in range(ib0, ib1):
                                en = math.erf((v0 + (iv + 0.5) * dv - mu) * inv)
                                spec[iv] += Ab * (en - ep)
                                ep = en
                        else:
                            iv0 = max(0, int(math.floor((mu - K * sg - v0) / dv)))
                            iv1 = min(nv, int(math.ceil((mu + K * sg - v0) / dv)))
                            if iv0 >= iv1:
                                continue
                            amp = A / (sg * SQRT2PI)
                            x0 = (v0 + iv0 * dv - mu) / sg
                            d = dv / sg
                            if d > 1.0:
                                for iv in range(iv0, iv1):
                                    x = x0 + (iv - iv0) * d
                                    spec[iv] += amp * math.exp(-0.5 * x * x)
                            else:
                                gg = math.exp(-0.5 * x0 * x0)
                                rr = math.exp(-(x0 * d + 0.5 * d * d))
                                cc = math.exp(-d * d)
                                for iv in range(iv0, iv1):
                                    spec[iv] += amp * gg
                                    gg *= rr
                                    rr *= cc
                    for iv in range(nv):
                        blk[jj, iv] = spec[iv]

                # ---- contribution metrics (positions in the user's length unit)
                if do_metrics:
                    if not (S0 > 0.0):
                        zpk[i, j] = np.nan
                        zew[i, j] = np.nan
                        plo[i, j] = np.nan
                        phi[i, j] = np.nan
                        frc[i, j] = np.nan
                        continue
                    zw = 0.0
                    fb = 0.0
                    emax = -1.0
                    zp = np.nan
                    for s in range(ns):
                        A = sA[s]
                        if not (A > 0.0):
                            continue
                        zw += A * sz[s]
                        e = A / sw[s]  # contribution per unit length
                        if e > emax:
                            emax = e
                            zp = sz[s]
                        if use_band:
                            lo = max(sz[s] - 0.5 * sw[s], z1)
                            hi = min(sz[s] + 0.5 * sw[s], z2)
                            if hi > lo:
                                fb += A * (hi - lo) / sw[s]
                    zpk[i, j] = zp
                    zew[i, j] = zw / S0
                    frc[i, j] = fb / S0 if use_band else np.nan
                    # cumulative contribution in increasing position, interpolated inside the cell
                    tlo = q_lo * S0
                    thi = q_hi * S0
                    cum = 0.0
                    got_lo = False
                    got_hi = False
                    zlo = np.nan
                    zhi = np.nan
                    for q in range(ns):
                        s = q if dirn > 0 else ns - 1 - q
                        A = sA[s]
                        if not (A > 0.0):
                            continue
                        edge = sz[s] - 0.5 * sw[s]
                        prev = cum
                        cum += A
                        if (not got_lo) and cum >= tlo:
                            zlo = edge + (tlo - prev) / A * sw[s]
                            got_lo = True
                        if (not got_hi) and cum >= thi:
                            zhi = edge + (thi - prev) / A * sw[s]
                            got_hi = True
                        if got_lo and got_hi:
                            break
                    plo[i, j] = zlo
                    phi[i, j] = zhi
            # ---- scatter the tile of spectra along contiguous memory
            if do_cube:
                if cube_v_inner:
                    for jj in range(nb):
                        for iv in range(nv):
                            I_cube[i, j0 + jj, iv] = blk[jj, iv]
                else:
                    for iv in range(nv):
                        for jj in range(nb):
                            I_cube[i, j0 + jj, iv] = blk[jj, iv]
