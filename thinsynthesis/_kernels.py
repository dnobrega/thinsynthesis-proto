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
BIN_SAMPLED_MAX = 0.25  # profile='bin': dv/sigma up to which sampling + correction is used
BIN_MARGIN = 2  # bins sampled beyond the window / truncation for the 4th-difference stencil

W_NE_NH, W_NE2, W_NE, W_NH, W_NONE = 0, 1, 2, 3, 4


@njit(fastmath=FM, cache=True)
def _safe_log(x):
    """log(x) with x <= 0 mapped to log(TINY); NaN stays NaN (flags the column)."""
    if math.isnan(x):
        return math.nan
    return math.log(max(x, TINY))


@njit(fastmath=FM, cache=True)
def _loglin(xk, xn, f):
    """Log-linear interpolation between a cell value and a neighbour (f = 0 -> xk)."""
    if f == 0.0:
        return xk
    return math.exp((1.0 - f) * _safe_log(xk) + f * _safe_log(xn))


# Inside an absorbing sample of optical thickness d, the attenuated emission falls as
# exp(-d u), with u in [0, 1] the distance from the face nearest to the observer in units
# of the sample width. These give its cumulative fraction, the inverse and the mean of u,
# with the uniform limit (d -> 0) and no overflow for large d.
@njit(fastmath=FM, cache=True)
def _att_cdf(d, u):
    """Fraction of the sample contribution within u of the observer-side face."""
    if d < 1e-9:
        return u
    return math.expm1(-d * u) / math.expm1(-d)


@njit(fastmath=FM, cache=True)
def _att_inv(d, F):
    """u such that _att_cdf(d, u) = F, in [0, 1].

    u = -log(1 - F (1 - e^-d)) / d. The ends are exact (F = 0 -> 0, F = 1 -> 1, also when
    e^-d underflows), and for F > 1/2 the argument is formed as (1 - F) + F e^-d, a sum
    of positive terms, so it never rounds to log(0) in an opaque sample."""
    if F <= 0.0:
        return 0.0
    if F >= 1.0:
        return 1.0
    if d < 1e-9:
        return F
    if F <= 0.5:
        u = -math.log1p(F * math.expm1(-d)) / d
    else:
        u = -math.log((1.0 - F) + F * math.exp(-d)) / d
    return min(max(u, 0.0), 1.0)


@njit(fastmath=FM, cache=True)
def _att_mean(d):
    """Mean of u, 1/d - 1/(e^d - 1): 1/2 for d -> 0, 1/d for large d."""
    if d < 1e-4:
        return 0.5 - d / 12.0
    if d > 50.0:
        return 1.0 / d
    return 1.0 / d - 1.0 / math.expm1(d)


@njit(fastmath=FM, cache=True)
def _cons_profile(xm, xk, xp, has_m, has_p, dist_m, dist_p, h, osub, nk, out):
    """Conservative sub-cell profile of a non-negative cell quantity (absorber or density).

    Linear about the geometric centre of the cell, x_k + s * o, with o the offset of each
    sub-cell midpoint towards cell k+1 (the offsets of equal sub-cells add up to zero, so
    the cell mean is exactly x_k). The slope is the smaller one-sided slope between cell
    centres when both have the same sign (minmod) and 0 at an extremum or an end of the
    line of sight, and it is limited so that the values at the faces (h = half width) stay
    between the neighbouring cell values: positive, monotone, never above the neighbours."""
    sl = 0.0
    if has_m and has_p:
        dm = xk - xm
        dp = xp - xk
        if dm * dp > 0.0:
            a = min(abs(dm) / dist_m, abs(dp) / dist_p, abs(dm) / h, abs(dp) / h)
            sl = a if dp > 0.0 else -a
    for s in range(nk):
        out[s] = xk + sl * osub[s]


# ----------------------------------------------------------------------------- table
@njit(fastmath=FM, cache=True)
def _locate(x, axis, uniform, x0, inv_d, mode):
    """Index i and weight w with axis[i] <= x <= axis[i+1]. ok=False -> outside ('zero').

    Bounds and weights always use the real nodes. For uniform axes the index is first
    guessed in O(1) and then corrected, so float32 axes whose steps drift by a few ULP
    (IDL/CHIANTI tables) never lose the last node."""
    n = axis.size
    if n == 1:
        return 0, 0.0, True
    if math.isnan(x):
        return 0, 0.0, False
    lo_tol = axis[0] - EDGE_TOL * (axis[1] - axis[0])
    hi_tol = axis[n - 1] + EDGE_TOL * (axis[n - 1] - axis[n - 2])
    if mode == 0 and not (lo_tol <= x <= hi_tol):
        return 0, 0.0, False
    if x <= axis[0]:
        return 0, 0.0, True
    if x >= axis[n - 1]:
        return n - 2, 1.0, True
    if uniform:
        i = min(max(int((x - x0) * inv_d), 0), n - 2)
        while i > 0 and x < axis[i]:
            i -= 1
        while i < n - 2 and x > axis[i + 1]:
            i += 1
    else:
        i = 0
        hi = n - 1
        while hi - i > 1:
            mid = (i + hi) >> 1
            if axis[mid] <= x:
                i = mid
            else:
                hi = mid
    return i, (x - axis[i]) / (axis[i + 1] - axis[i]), True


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
    AB0,
    AB1,
    AB2,  # (n1, n2, nlos) views; NE/NH/V/AB* may be dummies
    has_ne,
    has_nh,
    has_v,
    nab,  # number of absorbers in AB0..AB2 (0..3)
    sig_ab,  # (3,) cross section of each absorber [cm^2]; 1 for a plain alpha [cm^-1]
    cons_dens,  # sub-cells: rescale n_e and n_H so that each cell keeps its content
    nh_scale,
    wmode,
    ll,
    face_a,
    face_b,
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
    do_vr,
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
    vlo_o,
    vhi_o,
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
        bne = np.empty((JB, nlos) if has_ne else (1, 1), dtype=NE.dtype)
        bnh = np.empty((JB, nlos) if has_nh else (1, 1), dtype=NH.dtype)
        bv = np.empty((JB, nlos) if has_v else (1, 1), dtype=V.dtype)
        bab = np.empty((nab, JB, nlos) if nab > 0 else (1, 1, 1))
        fsub = np.empty(nsub_max)
        knsub = np.empty(nsub_max, dtype=np.int64)
        osub = np.empty(nsub_max)
        prof = np.empty((nab + 2 if do_refine else 1, nsub_max if do_refine else 1))  # absorbers, n_e, n_H
        lnT = np.empty(nlos)
        lne = np.empty(nlos)
        nsub = np.ones(nlos, dtype=np.int64)
        sA = np.empty(nsmax)
        smu = np.empty(nsmax)
        ssg = np.empty(nsmax)
        sz = np.empty(nsmax)
        sw = np.empty(nsmax)
        sdt = np.empty(nsmax)
        spec = np.empty(nv if do_cube else 1)
        spec_x = np.empty(nv if (do_cube and bin_profile) else 1)  # exact (erf) part
        pad = np.zeros(nv + 2 * BIN_MARGIN if (do_cube and bin_profile) else 1)  # sampled part
        blk = np.empty((JB, nv) if do_cube else (1, 1), dtype=np.float32)

        for u in range(c, nunits, nchunk):
            i = u // nt
            j0 = (u % nt) * JB
            nb = min(JB, n2 - j0)
            _gather(T, i, j0, nb, bT, inner_los)
            if has_ne:
                _gather(NE, i, j0, nb, bne, inner_los)
            if has_nh:
                _gather(NH, i, j0, nb, bnh, inner_los)
            if has_v:
                _gather(V, i, j0, nb, bv, inner_los)
            if nab > 0:
                _gather(AB0, i, j0, nb, bab[0], inner_los)
            if nab > 1:
                _gather(AB1, i, j0, nb, bab[1], inner_los)
            if nab > 2:
                _gather(AB2, i, j0, nb, bab[2], inner_los)

            for jj in range(nb):
                j = j0 + jj
                # Validate the raw cell values before any floor, log or interpolation:
                # T finite and > 0; n_e, n_H, alpha finite and >= 0; v finite. Anything else
                # makes the whole column NaN (counted by the driver), never a silent value.
                bad = False
                for k in range(nlos):
                    t = bT[jj, k]
                    if not (math.isfinite(t) and t > 0.0):
                        bad = True
                    if has_ne and not (math.isfinite(bne[jj, k]) and bne[jj, k] >= 0.0):
                        bad = True
                    if has_nh and not (math.isfinite(bnh[jj, k]) and bnh[jj, k] >= 0.0):
                        bad = True
                    for a in range(nab):  # each absorber on its own: no compensation
                        if not (math.isfinite(bab[a, jj, k]) and bab[a, jj, k] >= 0.0):
                            bad = True
                    if has_v and not math.isfinite(bv[jj, k]):
                        bad = True
                    lnT[k] = _safe_log(t)
                    lne[k] = _safe_log(bne[jj, k]) if has_ne else 0.0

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
                            m = min(nsub_max, math.ceil(jump / dlogT_ref))
                            nsub[k] = max(nsub[k], m)
                            nsub[kn] = max(nsub[kn], m)

                # ---- samples. Cell k spans the faces [fa[k], fb[k]] (coordinate values) and is
                # split into nsub[k] equal sub-cells. A whole cell uses its own values. A
                # sub-cell takes the shape of a log-linear profile (linear for v) from the cell
                # centre towards the neighbour on its side, at the sub-cell midpoint. Absorbers
                # (and n_e, n_H if cons_dens) instead take a slope-limited linear profile about
                # the geometric centre of the cell (_cons_profile): the sub-cells hold exactly
                # the cell content n_k * dl_k, values stay between the neighbouring cells, so
                # tau never depends on the refinement.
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
                    span = face_b[k] - face_a[k]
                    if nk > 1:
                        hw = 0.5 * abs(span)
                        kmc = km if has_m else k  # in-range indices (unused without a neighbour)
                        kpc = kp if has_p else k
                        for s in range(nk):
                            off = (face_a[k] + span * (s + 0.5) / nk - ll[k]) * dirn  # > 0 towards k+1
                            osub[s] = span * ((s + 0.5) / nk - 0.5) * dirn  # from the geometric centre
                            fsub[s] = 0.0
                            knsub[s] = k
                            if off < 0.0 and has_m:
                                fsub[s] = min(-off / dist_m, 1.0)
                                knsub[s] = km
                            elif off > 0.0 and has_p:
                                fsub[s] = min(off / dist_p, 1.0)
                                knsub[s] = kp
                        for a in range(nab):
                            _cons_profile(
                                bab[a, jj, kmc], bab[a, jj, k], bab[a, jj, kpc], has_m, has_p,
                                dist_m, dist_p, hw, osub, nk, prof[a],
                            )  # fmt: skip
                        if cons_dens:
                            if has_ne:
                                _cons_profile(
                                    bne[jj, kmc], bne[jj, k], bne[jj, kpc], has_m, has_p,
                                    dist_m, dist_p, hw, osub, nk, prof[nab],
                                )  # fmt: skip
                            if has_nh:
                                _cons_profile(
                                    bnh[jj, kmc], bnh[jj, k], bnh[jj, kpc], has_m, has_p,
                                    dist_m, dist_p, hw, osub, nk, prof[nab + 1],
                                )  # fmt: skip
                    for s in range(nk):
                        e0 = face_a[k] + span * s / nk
                        e1 = face_a[k] + span * (s + 1) / nk
                        pc = 0.5 * (e0 + e1)
                        wu = abs(e1 - e0)
                        w = wu * ucm
                        if nk == 1:
                            xT = lnT[k]
                            xne = lne[k]
                            ne_s = bne[jj, k] if has_ne else 1.0
                            nh_s = bnh[jj, k] * nh_scale if has_nh else 1.0
                            mu = vsign * bv[jj, k] if has_v else 0.0
                            al_s = 0.0
                            for a in range(nab):
                                al_s += sig_ab[a] * bab[a, jj, k]
                        else:
                            f = fsub[s]
                            kn = knsub[s]
                            g = 1.0 - f
                            xT = g * lnT[k] + f * lnT[kn]
                            if cons_dens:
                                ne_s = prof[nab, s] if has_ne else 1.0
                                xne = _safe_log(ne_s) if has_ne else 0.0
                            else:
                                xne = g * lne[k] + f * lne[kn]
                                ne_s = math.exp(xne) if has_ne else 1.0
                            if has_nh:
                                if cons_dens:
                                    nh_s = prof[nab + 1, s] * nh_scale
                                else:
                                    nh_s = _loglin(bnh[jj, k], bnh[jj, kn], f) * nh_scale
                            else:
                                nh_s = 1.0
                            mu = vsign * (g * bv[jj, k] + f * bv[jj, kn]) if has_v else 0.0
                            al_s = 0.0
                            for a in range(nab):
                                al_s += sig_ab[a] * prof[a, s]
                        if wmode == W_NE_NH:
                            W = ne_s * nh_s
                        elif wmode == W_NE2:
                            W = ne_s * ne_s
                        elif wmode == W_NE:
                            W = ne_s
                        elif wmode == W_NH:
                            W = nh_s
                        else:
                            W = 1.0
                        dt = al_s * w
                        R = _response(
                            xT * INV_LN10, xne * INV_LN10, tab, at, ut, t0, it, an, un, n0, inn, mT, mN
                        )
                        if not (math.isfinite(xT) and math.isfinite(xne) and math.isfinite(W)):
                            bad = True
                        if not (math.isfinite(mu) and math.isfinite(dt)):
                            bad = True
                        sA[ns] = W * R * w
                        smu[ns] = mu
                        ssg[ns] = math.sqrt(a_th * math.exp(xT) + beta)
                        sz[ns] = pc
                        sw[ns] = wu
                        sdt[ns] = dt
                        ns += 1

                # ---- non-finite input in the column (NaN/inf in T, n_e, n_H, v or alpha):
                # every output of the column is NaN, nothing is silently dropped
                if bad:
                    if do_vr:
                        vlo_o[i, j] = np.inf
                        vhi_o[i, j] = -np.inf
                        continue
                    M0o[i, j] = np.nan
                    M1o[i, j] = np.nan
                    M2o[i, j] = np.nan
                    if nab > 0:
                        tau_o[i, j] = np.nan
                    if do_cube:
                        for iv in range(nv):
                            blk[jj, iv] = np.nan
                    if do_metrics:
                        zpk[i, j] = np.nan
                        zew[i, j] = np.nan
                        plo[i, j] = np.nan
                        phi[i, j] = np.nan
                        frc[i, j] = np.nan
                    continue

                # ---- continuum absorption towards the observer: every sample, emitting or
                # not, adds its dtau; each contribution is multiplied by exp(-tau in front) and
                # by the exact factor for a source constant inside the sample,
                # (1 - exp(-dtau)) / dtau = -expm1(-dtau) / dtau (1 for dtau = 0)
                if nab > 0:
                    tau = 0.0
                    for q in range(ns):
                        s = ns - 1 - q if obs_rev else q
                        dt = sdt[s]
                        att = -math.expm1(-dt) / dt if dt > 0.0 else 1.0
                        sA[s] *= math.exp(-tau) * att
                        tau += dt
                    tau_o[i, j] = tau

                # ---- velocity-axis pass: only the column maximum and the extent are needed
                if do_vr:
                    Amax = 0.0
                    for s in range(ns):
                        Amax = max(Amax, sA[s])
                    cut = cut_rel * Amax
                    vlo = np.inf
                    vhi = -np.inf
                    for s in range(ns):
                        A = sA[s]
                        if not (A > cut) or not (A > 0.0):
                            continue
                        vlo = min(vlo, smu[s] - K * ssg[s])
                        vhi = max(vhi, smu[s] + K * ssg[s])
                    vlo_o[i, j] = vlo
                    vhi_o[i, j] = vhi
                    continue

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
                    if bin_profile:
                        for iv in range(nv):
                            spec_x[iv] = 0.0
                        for iv in range(nv + 2 * BIN_MARGIN):
                            pad[iv] = 0.0
                    cut = cut_rel * Amax
                    for s in range(ns):
                        A = sA[s]
                        if not (A > cut) or not (A > 0.0):
                            continue
                        mu = smu[s]
                        sg = ssg[s]
                        if bin_profile and dv > BIN_SAMPLED_MAX * sg:
                            # narrow profile (< 4 bins per sigma): exact bin integrals with erf
                            ib0 = max(0, math.floor((mu - K * sg - v0) / dv + 0.5))
                            ib1 = min(nv, math.ceil((mu + K * sg - v0) / dv + 0.5))
                            if ib0 >= ib1:
                                continue
                            inv = INV_SQRT2 / sg
                            Ab = 0.5 * A / dv
                            ep = math.erf((v0 + (ib0 - 0.5) * dv - mu) * inv)
                            for iv in range(ib0, ib1):
                                en = math.erf((v0 + (iv + 0.5) * dv - mu) * inv)
                                spec_x[iv] += Ab * (en - ep)
                                ep = en
                            continue
                        if bin_profile:
                            # resolved profile: sample at bin centres, also BIN_MARGIN bins
                            # beyond the window and beyond +-K sigma, so that the per-column
                            # correction below only ever sees real samples next to an output bin
                            ia = max(-BIN_MARGIN, math.floor((mu - K * sg - v0) / dv) - BIN_MARGIN)
                            ib = min(nv + BIN_MARGIN, math.ceil((mu + K * sg - v0) / dv) + BIN_MARGIN)
                            if ia >= ib:
                                continue
                            amp = A / (sg * SQRT2PI)
                            d = dv / sg
                            x0 = (v0 + ia * dv - mu) / sg
                            gg = math.exp(-0.5 * x0 * x0)
                            rr = math.exp(-(x0 * d + 0.5 * d * d))
                            cc = math.exp(-d * d)
                            for iv in range(ia, ib):
                                pad[iv + BIN_MARGIN] += amp * gg
                                gg *= rr
                                rr *= cc
                            continue
                        iv0 = max(0, math.floor((mu - K * sg - v0) / dv))
                        iv1 = min(nv, math.ceil((mu + K * sg - v0) / dv))
                        if iv0 >= iv1:
                            continue
                        amp = A / (sg * SQRT2PI)
                        x0 = (v0 + iv0 * dv - mu) / sg
                        d = dv / sg
                        if d > 1.0:
                            for iv in range(iv0, iv1):
                                x = x0 + (iv - iv0) * d
                                spec[iv] += amp * math.exp(-0.5 * x * x)
                            continue
                        # Gaussian recurrence at the bin centres: 3 exp per contribution
                        gg = math.exp(-0.5 * x0 * x0)
                        rr = math.exp(-(x0 * d + 0.5 * d * d))
                        cc = math.exp(-d * d)
                        for iv in range(iv0, iv1):
                            spec[iv] += amp * gg
                            gg *= rr
                            rr *= cc
                    if bin_profile:
                        # Bin averages of the sampled (resolved, dv <= sigma/4) part. Averaging
                        # is linear, so the Euler-Maclaurin correction in central differences
                        # is applied once per column: f + d2 f / 24 - 17 d4 f / 5760
                        # (<= 1.3e-6 of the peak at dv = sigma/4). The samples extend
                        # BIN_MARGIN bins beyond the window, so edge bins are as accurate as
                        # interior ones; the tiny ringing (~1e-8 of the peak) where a profile
                        # is truncated is clipped at zero, so the cube is never negative.
                        for iv in range(nv):
                            q = iv + BIN_MARGIN
                            d2 = pad[q - 1] - 2.0 * pad[q] + pad[q + 1]
                            d4 = pad[q - 2] - 4.0 * pad[q - 1] + 6.0 * pad[q] - 4.0 * pad[q + 1] + pad[q + 2]
                            blk[jj, iv] = max(pad[q] + d2 / 24.0 - 17.0 * d4 / 5760.0, 0.0) + spec_x[iv]
                    else:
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
                    # Each sample spans [lo, hi] = z +- w/2. Its contribution is spread
                    # uniformly, or as exp(-dtau u) from the observer-side face when the
                    # sample itself absorbs, for the centroid, the band fraction and the
                    # quantiles. z_peak is the centre of the sample with the largest mean
                    # contribution per unit length.
                    obs_hi = obs_rev == (dirn > 0)  # observer at the high-coordinate end
                    zw = 0.0
                    fb = 0.0
                    emax = -1.0
                    zp = np.nan
                    for s in range(ns):
                        A = sA[s]
                        if not (A > 0.0):
                            continue
                        d = sdt[s]
                        lo = sz[s] - 0.5 * sw[s]
                        hi = sz[s] + 0.5 * sw[s]
                        mu_u = _att_mean(d)
                        zw += A * ((hi - mu_u * sw[s]) if obs_hi else (lo + mu_u * sw[s]))
                        e = A / sw[s]  # mean contribution per unit length
                        if e > emax:
                            emax = e
                            zp = sz[s]
                        if use_band:
                            a = max(lo, z1)
                            b = min(hi, z2)
                            if b > a:
                                if obs_hi:
                                    fr = _att_cdf(d, (hi - a) / sw[s]) - _att_cdf(d, (hi - b) / sw[s])
                                else:
                                    fr = _att_cdf(d, (b - lo) / sw[s]) - _att_cdf(d, (a - lo) / sw[s])
                                fb += A * fr
                    zpk[i, j] = zp
                    zew[i, j] = zw / S0
                    frc[i, j] = fb / S0 if use_band else np.nan
                    # cumulative contribution in increasing position, inverted inside the sample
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
                        d = sdt[s]
                        lo = sz[s] - 0.5 * sw[s]
                        hi = sz[s] + 0.5 * sw[s]
                        prev = cum
                        cum += A
                        for h in range(2):
                            if h == 0:
                                if got_lo or cum < tlo:
                                    continue
                                t = min(max((tlo - prev) / A, 0.0), 1.0)
                            else:
                                if got_hi or cum < thi:
                                    continue
                                t = min(max((thi - prev) / A, 0.0), 1.0)
                            # t = fraction of this sample below the quantile, from lo upwards
                            if obs_hi:
                                zq = hi - _att_inv(d, 1.0 - t) * sw[s]
                            else:
                                zq = lo + _att_inv(d, t) * sw[s]
                            if h == 0:
                                zlo = zq
                                got_lo = True
                            else:
                                zhi = zq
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
