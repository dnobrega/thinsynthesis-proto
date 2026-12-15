"""Optically thin synthesis along a Cartesian line of sight."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from timeit import default_timer as timer

import numba
import numpy as np

from . import _kernels as K
from .constants import AMU_G, C_KMS, K_B_CGS, LENGTH_UNITS
from .opacity import Opacity
from .response import WEIGHTS, Response

AXES = {"x": 0, "y": 1, "z": 2}


# units of W * dl (dl in cm) for each density weight
WEIGHT_UNITS = {"ne_nh": " cm^-5", "ne2": " cm^-5", "ne": " cm^-2", "nh": " cm^-2", "none": " cm"}


@dataclass
class SynthesisResult:
    """Output maps have the transverse shape of the input (LOS axis removed), in the same
    memory order as the input temperature (F input -> F maps and F cube).

    M0   : integrated signal, sum of eps*dl with eps = W*R. Units: [R] * [W] * cm, e.g.
           [R] cm^-5 for the default weight n_e n_H (see ``info["units"]``).
    M1, M2 : emission-weighted Doppler velocity and width [km/s] (analytic); None when
           no velocity was given. For kind='band' M2 has no thermal part.
    I    : (n_a, n_b, nv) spectral cube [M0 units / (km/s)], kind='line' only, else None
    v    : (nv,) Doppler velocity [km/s], > 0 = away from the observer (redshift), or None
    wavelength : (nv,) lambda0 * (1 + v/c), in the units of lambda0, if it was given.
           I stays per km/s; ``I_lambda()`` converts it to per unit of lambda0.
    metrics (optional): z_peak, z_mean, z_lo, z_hi, frac_band in the LOS length unit
    tau  : total optical depth along the LOS (only with absorption)
    """

    M0: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    I: np.ndarray | None = None
    v: np.ndarray | None = None
    wavelength: np.ndarray | None = None
    z_peak: np.ndarray | None = None
    z_mean: np.ndarray | None = None
    z_lo: np.ndarray | None = None
    z_hi: np.ndarray | None = None
    frac_band: np.ndarray | None = None
    tau: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def __getitem__(self, key):
        return getattr(self, key)

    def I_lambda(self):
        """Spectral cube per unit wavelength: I_lambda = I_v * c / lambda0 (c in km/s), in
        [M0 units / unit of lambda0]. Returns a new array (same memory order as I)."""
        lam0 = self.info.get("lambda0")
        if self.I is None or not lam0:
            raise ValueError("I_lambda needs a spectral cube and a response with lambda0")
        return self.I * np.float32(C_KMS / lam0)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _los_axis(los, ndim):
    if isinstance(los, str):
        if los.lower() not in AXES:
            raise ValueError("los must be 'x', 'y', 'z' or an axis index")
        return AXES[los.lower()]
    ax = int(los)
    if not -ndim <= ax < ndim:
        raise ValueError(f"los axis {los} out of range for {ndim}D arrays")
    return ax % ndim


def _cell_faces(ll, dl, faces, dirn):
    """Return (fa, fb): the two faces of every cell, as coordinate values, fa on the
    side of index k-1 and fb on the side of k+1."""
    n = ll.size
    if faces is not None:
        if dl is not None:
            raise ValueError("give either faces or dl, not both")
        fc = np.asarray(faces, dtype=np.float64).ravel()
        if fc.size != n + 1 or not np.all(np.isfinite(fc)):
            raise ValueError(f"faces must have n_los + 1 = {n + 1} finite values")
        if not np.all(np.diff(fc) * dirn > 0):
            raise ValueError("faces must be strictly monotonic in the same direction as coord")
        if not np.all((ll - fc[:-1]) * dirn >= 0) or not np.all((fc[1:] - ll) * dirn >= 0):
            raise ValueError("every coord value must lie between its two faces")
        return fc[:-1].copy(), fc[1:].copy()
    if dl is not None:
        w = np.asarray(dl, dtype=np.float64).ravel()
        if w.size != n or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("dl must have the LOS length and be finite and > 0")
        return ll - 0.5 * dirn * w, ll + 0.5 * dirn * w
    if n < 2:
        raise ValueError("a single-cell LOS needs dl or faces")
    mid = 0.5 * (ll[1:] + ll[:-1])
    fc = np.concatenate(([2 * ll[0] - mid[0]], mid, [2 * ll[-1] - mid[-1]]))
    return fc[:-1], fc[1:]


def _validate_options(
    observer_side,
    dv,
    v_range,
    profile,
    refine_dlogT,
    n_sub_max,
    k_sigma,
    eps_cut_rel,
    band_frac,
    quantiles,
    xi,
    instr,
    crop_rel,
    z_band,
    max_cube_gb,
):
    def pos(name, x):
        if not (isinstance(x, (int, float, np.number)) and math.isfinite(x) and x > 0):
            raise ValueError(f"{name} must be a finite number > 0, got {x!r}")

    if observer_side not in (1, -1):
        raise ValueError("observer_side must be +1 or -1")
    pos("dv", dv)
    pos("refine_dlogT", refine_dlogT)
    pos("k_sigma", k_sigma)
    if profile not in ("bin", "sample"):
        raise ValueError("profile must be 'bin' or 'sample'")
    if int(n_sub_max) != n_sub_max or n_sub_max < 1:
        raise ValueError("n_sub_max must be an integer >= 1")
    if v_range is not None:
        lo, hi = map(float, v_range)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError("v_range must be finite with vmin < vmax")
    if not 0.0 <= eps_cut_rel < 1.0:
        raise ValueError("eps_cut_rel must be in [0, 1)")
    if not 0.0 < band_frac < 1.0:
        raise ValueError("band_frac must be in (0, 1)")
    q0, q1 = map(float, quantiles)
    if not 0.0 <= q0 <= q1 <= 1.0:
        raise ValueError("quantiles must satisfy 0 <= q_lo <= q_hi <= 1")
    for name, x in (("xi", xi), ("instr", instr)):
        if not (math.isfinite(x) and x >= 0):
            raise ValueError(f"{name} must be finite and >= 0")
    if crop_rel is not None and not 0.0 < crop_rel < 1.0:
        raise ValueError("crop_rel must be in (0, 1)")
    if z_band is not None:
        z1, z2 = map(float, z_band)
        if not (math.isfinite(z1) and math.isfinite(z2) and z1 < z2):
            raise ValueError("z_band must be (z1, z2) with z1 < z2")
    if max_cube_gb is not None:
        pos("max_cube_gb", max_cube_gb)


def _check_3d(name, a, shape):
    if a is None:
        return None
    a = np.asarray(a)
    if a.shape != shape:
        raise ValueError(f"{name} has shape {a.shape}, expected {shape}")
    if a.dtype not in (np.float32, np.float64):
        a = a.astype(np.float32)
    return a


def synthesize(
    response: Response,
    T,
    ne,
    v=None,
    *,
    los="z",
    coord,
    dl=None,
    faces=None,
    nh=None,
    rho=None,
    grph=None,
    alpha=None,
    opacity=None,
    length_unit="Mm",
    observer_side=+1,
    periodic=None,
    # spectral line
    cube=True,
    dv=1.0,
    v_range=None,
    xi=0.0,
    instr=0.0,
    k_sigma=5.0,
    profile="bin",
    eps_cut_rel=1e-8,
    crop_rel=None,
    crop_copy=False,
    max_cube_gb=8.0,
    # refinement
    refine=True,
    refine_dlogT=0.05,
    n_sub_max=8,
    conserve_density=False,
    band_frac=1e-3,
    # metrics
    metrics=False,
    z_band=None,
    quantiles=(0.05, 0.95),
    showtime=False,
):
    """Synthesize the emission of ``response`` along one Cartesian axis.

    Inputs (3D arrays of identical shape, any memory order: C, F or strided views;
    float32 or float64; never copied)
    ------
    T  : temperature [K]
    ne : electron density [cm^-3]. May be None only for an R(T) table (1D) with weight
         'nh' or 'none', which never use n_e.
    v  : velocity component along the LOS axis [km/s] (needed for kind='line')
    nh : hydrogen density [cm^-3], or give ``rho`` [g cm^-3] and ``grph`` [g per H atom]
         instead (n_H = rho/grph, computed on the fly). Needed by weights 'ne_nh' and 'nh'.
    alpha : optional absorption coefficient [cm^-1] (grey continuum)
    opacity : optional ``Opacity`` (e.g. ``Opacity.bf_h_he(195.119, n_HI=..., n_HeI=...,
        n_HeII=...)``): alpha = sum_i n_i sigma_i is formed inside the kernel from the
        populations, without a 3D alpha array. Exclusive with ``alpha``.
        Absorption: every sample adds dtau = alpha ds, emitting or not; each contribution
        is attenuated by exp(-tau in front) * (1 - exp(-dtau)) / dtau, before the moments,
        the cube and the metrics. ``tau`` returns the total optical depth.

    Geometry
    --------
    los   : 'x' | 'y' | 'z' or axis index of the LOS in the arrays
    coord : 1D cell-centre coordinates along the LOS (strictly monotonic), in length_unit
    faces : optional 1D cell faces (n_los + 1 values, monotonic like coord, each centre
        inside its cell). Default: midpoints between centres, and the end cells mirrored
        (widths = |gradient(coord)|). Faces fix the integration widths, the sub-cell
        positions and the contribution metrics; on stretched grids a cell is not
        symmetric about its centre.
    dl    : 1D cell widths, alternative to ``faces``: cells are then centre +- dl/2 (they
        may overlap or leave gaps on stretched grids; prefer ``faces``)
    length_unit : 'cm', 'km' or 'Mm' (bifrost-proto uses Mm)
    observer_side : +1 the observer is at the + end of the LOS axis (e.g. above the box for
        LOS z with z upwards), -1 at the - end. Doppler v_D = -observer_side * v.
    periodic : neighbours wrap around in the refinement (default: True for x/y, False for z)

    Spectral options (kind='line')
    ----------------
    cube : compute I(v) (False: only moments, much faster)
    dv, v_range : velocity bin [km/s] and optional (vmin, vmax). By default a first
        moments-only pass finds the velocity extent (centroid +- k_sigma widths) of every
        contribution the cube will receive, so no emission falls outside the axis.
    xi, instr : non-thermal and instrumental Gaussian widths (1-sigma) [km/s]
    profile : 'bin' (default; Gaussian integrated over each bin with erf: sum(I)*dv = M0
        for any dv) or 'sample' (Gaussian evaluated at bin centres; faster, but only
        conserves flux when dv is well below the narrowest width, dv <~ sigma)
    eps_cut_rel : contributions below this fraction of the column maximum are skipped
        in the cube (never in the moments)
    crop_rel : e.g. 1e-6 -> drop the velocity bins at both ends where max_xy I < crop_rel *
        max(I). By default the result is a view that keeps the full buffer alive;
        ``crop_copy=True`` returns a compact copy (less retained memory, higher peak).
    max_cube_gb : refuse (ValueError, before allocating) a cube array larger than this; None
        disables the check. The peak also includes the kernel scratch (a few MB per
        thread) and, with crop_copy=True, the cropped copy.

    Refinement
    ----------
    refine : split cells where log10 T jumps by more than refine_dlogT between neighbours
        (and the jump overlaps the response band), into up to n_sub_max sub-cells with
        log-linear T, n_e, n_H and linear v. Each cell keeps its own width. Absorbers are
        always reconstructed conservatively: a linear sub-cell profile rescaled so that
        each cell keeps its content n_k dl_k (positive, bounded, no spike next to an empty
        cell), so tau does not depend on the refinement.
    conserve_density : use the same conservative linear profile for n_e and n_H in the
        emission (default False: plain log-linear sub-cell values, as before 0.4.0)

    Metrics
    -------
    metrics : True -> z_peak (centre of the sample with the largest mean contribution per
        unit length), z_mean (contribution-weighted), z_lo / z_hi (``quantiles`` of the
        cumulative contribution) and frac_band (fraction of M0 coming from ``z_band`` =
        (z1, z2)). Inside a sample the contribution is spread uniformly, or as
        exp(-dtau u) from the observer-side face when the sample absorbs, so they are
        exact for any optical thickness of the sample.
    """
    t_all = timer()
    if not isinstance(response, Response):
        raise TypeError("response must be a thinsynthesis.Response")
    T = np.asarray(T)
    if T.ndim != 3:
        raise ValueError("T must be a 3D array")
    if T.dtype not in (np.float32, np.float64):
        T = T.astype(np.float32)
    shape = T.shape
    ne = _check_3d("ne", ne, shape)
    v = _check_3d("v", v, shape)
    nh = _check_3d("nh", nh, shape)
    rho = _check_3d("rho", rho, shape)
    alpha = _check_3d("alpha", alpha, shape)
    if opacity is not None and alpha is not None:
        raise ValueError("give either alpha or opacity, not both")
    if alpha is not None:
        opacity = Opacity.grey(alpha)
    if opacity is not None and not isinstance(opacity, Opacity):
        raise TypeError("opacity must be a thinsynthesis.Opacity")
    absorbers = (
        [_check_3d(f"population of {sp}", a, shape) for sp, a in zip(opacity.species, opacity.populations)]
        if opacity is not None
        else []
    )
    if any(a is None for a in absorbers):  # never let a dummy array stand for a field
        raise ValueError("every absorber population must be a 3D array")
    lam_op = opacity.wavelength_A if opacity is not None else None
    if lam_op is not None and response.lambda0 is not None and abs(response.lambda0 / lam_op - 1) > 0.01:
        warnings.warn(
            f"the opacity is evaluated at {lam_op} A but the response has lambda0 = {response.lambda0}; "
            "if lambda0 is in Angstrom, they should normally be the same line or band",
            stacklevel=2,
        )
    sig_ab = np.zeros(3)
    sig_ab[: len(absorbers)] = opacity.sigma_cm2 if opacity is not None else ()
    has_abs = opacity is not None

    _validate_options(
        observer_side,
        dv,
        v_range,
        profile,
        refine_dlogT,
        n_sub_max,
        k_sigma,
        eps_cut_rel,
        band_frac,
        quantiles,
        xi,
        instr,
        crop_rel,
        z_band,
        max_cube_gb,
    )
    if ne is None and (response.ne_dependent or response.weight not in ("nh", "none")):
        raise ValueError("ne is required unless the table is R(T) (1D) and weight is 'nh' or 'none'")

    is_line = response.kind == "line"
    if is_line and v is None:
        raise ValueError("kind='line' needs the LOS velocity v (use zeros for a static atmosphere)")
    needs_nh = response.weight in ("ne_nh", "nh")
    if needs_nh:
        if nh is not None and rho is not None:
            raise ValueError("give either nh or rho (+grph), not both")
        if nh is not None:
            nh_arr, nh_scale = nh, 1.0
        elif rho is not None:
            if grph is None or not (math.isfinite(grph) and grph > 0):
                raise ValueError("rho needs a finite grph > 0 (mean mass per hydrogen atom, g)")
            nh_arr, nh_scale = rho, 1.0 / float(grph)
        else:
            raise ValueError(f"weight '{response.weight}' needs nh or rho+grph")
    else:
        nh_arr, nh_scale = None, 1.0

    # ---- geometry
    ax = _los_axis(los, 3)
    if length_unit not in LENGTH_UNITS:
        raise ValueError(f"length_unit must be one of {tuple(LENGTH_UNITS)}")
    ucm = LENGTH_UNITS[length_unit]
    nlos = shape[ax]
    ll = np.asarray(coord, dtype=np.float64).ravel()
    if ll.size != nlos:
        raise ValueError(f"coord has {ll.size} points, the LOS axis has {nlos}")
    if not np.all(np.isfinite(ll)):
        raise ValueError("coord must be finite")
    d = np.diff(ll)
    if nlos > 1 and not (np.all(d > 0) or np.all(d < 0)):
        raise ValueError("coord must be strictly monotonic")
    dirn = 1.0 if (nlos < 2 or d[0] > 0) else -1.0
    fa, fb = _cell_faces(ll, dl, faces, dirn)
    dl = np.abs(fb - fa)
    if periodic is None:
        periodic = ax != 2
    dist_next = np.ones(nlos)
    dist_next[:-1] = np.abs(d)
    if periodic:
        # across the periodic boundary: last centre -> its outer face + first outer face -> first centre
        dist_next[-1] = abs(fb[-1] - ll[-1]) + abs(ll[0] - fa[0])
    obs_rev = observer_side * dirn > 0  # observer nearest to the last index

    # ---- layout: (row, other, los) with row = transverse axis with the largest stride
    tr = [a for a in range(3) if a != ax]
    st = T.strides
    row, other = (tr[0], tr[1]) if abs(st[tr[0]]) >= abs(st[tr[1]]) else (tr[1], tr[0])
    perm = (row, other, ax)

    def P(a):
        return np.transpose(a, perm) if a is not None else K_DUMMY

    Tp = P(T)
    inner_los = abs(Tp.strides[2]) <= abs(Tp.strides[1])
    n1 = Tp.shape[0]

    # output layout follows the input: F input -> F outputs (bifrost-proto convention)
    fortran = T.flags.f_contiguous and not T.flags.c_contiguous
    order = "F" if fortran else "C"
    tshape = tuple(shape[a] for a in tr)  # (n_a, n_b) in input order
    tperm = (0, 1) if tr[0] == row else (1, 0)  # input-order maps -> (row, other)

    def new_map(on=True):
        if not on:
            return np.empty((1, 1), dtype=np.float32), None
        m = np.empty(tshape, dtype=np.float32, order=order)
        return np.transpose(m, tperm), m

    # ---- physics constants
    a_th = (K_B_CGS / (response.m_u * AMU_G) / 1e10) if response.m_u else 0.0  # km2 s-2 K-1
    beta = float(xi) ** 2 + float(instr) ** 2
    vsign = -float(observer_side)
    lTlo, lThi = response.logT_band(band_frac)
    rargs = response.kernel_args()

    # ---- maps
    M0v, M0 = new_map()
    M1v, M1 = new_map()
    M2v, M2 = new_map()
    zpv, zp = new_map(metrics)
    zev, ze = new_map(metrics)
    plv, pl = new_map(metrics)
    phv, ph = new_map(metrics)
    fbv, fb_map = new_map(metrics)
    tav, ta = new_map(has_abs)
    use_band = bool(metrics) and z_band is not None
    z1, z2 = (float(z_band[0]), float(z_band[1])) if use_band else (0.0, 0.0)

    def run(do_cube, do_vr, I_view, cube_v_inner, vmin, do_metrics, vlo, vhi):
        K.synth_kernel(
            Tp,
            P(ne),
            P(nh_arr),
            P(v),
            *(P(absorbers[a]) if a < len(absorbers) else K_DUMMY for a in range(3)),
            ne is not None,
            nh_arr is not None,
            v is not None,
            len(absorbers),
            sig_ab,
            bool(conserve_density),
            nh_scale,
            WEIGHTS.index(response.weight),
            ll,
            fa,
            fb,
            ucm,
            dist_next,
            dirn,
            bool(periodic),
            vsign,
            bool(inner_los),
            bool(obs_rev),
            bool(refine),
            float(refine_dlogT),
            int(n_sub_max),
            lTlo,
            lThi,
            *rargs,
            a_th,
            beta,
            do_cube,
            do_vr,
            float(vmin),
            float(dv),
            float(k_sigma),
            profile == "bin",
            float(eps_cut_rel),
            bool(cube_v_inner),
            do_metrics,
            use_band,
            z1,
            z2,
            float(quantiles[0]),
            float(quantiles[1]),
            I_view,
            M0v,
            M1v,
            M2v,
            zpv,
            zev,
            plv,
            phv,
            fbv,
            tav,
            vlo,
            vhi,
            numba.get_num_threads(),
        )

    dummy_map = np.empty((1, 1), dtype=np.float32)
    dummy_cube = np.empty((1, 1, 1), dtype=np.float32)
    do_cube = bool(cube) and is_line
    t_v = timer()
    if do_cube:
        if v_range is None:
            # pass 1 (moments only): velocity extent of every contribution the cube receives
            vlo = np.empty((n1, Tp.shape[1]))
            vhi = np.empty((n1, Tp.shape[1]))
            run(False, True, dummy_cube, True, 0.0, False, vlo, vhi)
            ok = np.isfinite(vlo) & np.isfinite(vhi)
            lo, hi = (float(vlo[ok].min()), float(vhi[ok].max())) if ok.any() else (-dv, dv)
        else:
            lo, hi = map(float, v_range)
        vmin = math.floor(lo / dv) * dv
        nv = round((math.ceil(hi / dv) * dv - vmin) / dv) + 1
        gb = 4.0 * nv * math.prod(tshape) / 1e9
        if max_cube_gb is not None and gb > max_cube_gb:
            raise ValueError(
                f"the cube would need {gb:.2f} GB ({nv} velocity bins of {dv} km/s from {vmin:.1f} km/s) "
                f"> max_cube_gb={max_cube_gb}. Use a larger dv, a v_range, cube=False, or raise max_cube_gb."
            )
        v_axis = (vmin + dv * np.arange(nv)).astype(np.float32)
        I_full = np.empty(tshape + (nv,), dtype=np.float32, order=order)
        I_view = np.transpose(I_full, tperm + (2,))
        cube_v_inner = abs(I_view.strides[2]) <= abs(I_view.strides[1])
    else:
        vmin, v_axis, I_full, I_view, cube_v_inner = 0.0, None, None, dummy_cube, True
    t_v = timer() - t_v

    t_k = timer()
    run(do_cube, False, I_view, cube_v_inner, vmin, bool(metrics), dummy_map, dummy_map)
    t_k = timer() - t_k

    if do_cube and crop_rel:
        # fmax ignores the NaN spectra of invalid columns (they stay NaN in the cropped cube);
        # if every column is invalid, mx is all NaN, nothing is kept and the cube is not cropped
        mx = np.fmax.reduce(np.fmax.reduce(I_full, axis=0), axis=0)
        keep = mx > float(crop_rel) * mx.max()
        if np.any(keep):
            i0 = int(np.argmax(keep))
            i1 = nv - int(np.argmax(keep[::-1]))
            I_full, v_axis = I_full[..., i0:i1], v_axis[i0:i1]
            if crop_copy:
                I_full = np.array(I_full, order=order)
    wl = None
    if do_cube and response.lambda0:
        wl = (response.lambda0 * (1.0 + v_axis.astype(np.float64) / C_KMS)).astype(np.float64)
    if has_abs and not absorbers:  # every cross section is 0 at this wavelength: tau = 0
        ta[...] = np.where(np.isnan(M0), np.nan, 0.0)
    n_invalid = int(np.count_nonzero(np.isnan(M0)))
    info = {
        "response": response.name,
        "kind": response.kind,
        "lambda0": response.lambda0,
        "refine": bool(refine),
        "refine_dlogT": float(refine_dlogT),
        "n_sub_max": int(n_sub_max),
        "band_frac": float(band_frac),
        "conserve_density": bool(conserve_density),
        "subcell_profile": "T, v: interpolated; n_e, n_H: "
        + ("slope-limited linear (conservative)" if conserve_density else "log-linear")
        + "; absorbers: slope-limited linear (conservative)",
        **(opacity.info() if has_abs else {}),
        "xi": float(xi),
        "instr": float(instr),
        **(
            {
                "dv": float(dv),
                "profile": profile,
                "k_sigma": float(k_sigma),
                "eps_cut_rel": float(eps_cut_rel),
                "crop_rel": None if crop_rel is None else float(crop_rel),
                "v_range": None if v_range is None else f"{float(v_range[0])},{float(v_range[1])}",
            }
            if do_cube
            else {}
        ),
        "weight": response.weight,
        "units": f"[{response.units or 'R'}]{WEIGHT_UNITS[response.weight]} (M0)",
        "length_unit": length_unit,
        "los_axis": ax,
        "observer_side": observer_side,
        "periodic": bool(periodic),
        "order": order,
        "time_velocity_axis": t_v,
        "time_kernel": t_k,
        "time_total": timer() - t_all,
        "n_invalid_columns": n_invalid,
        "n_nonfinite_columns": n_invalid,  # 0.2.0 name, kept for compatibility
    }
    if showtime:
        print(f"thinsynthesis: v-axis {t_v:.3f} s, kernel {t_k:.3f} s, total {info['time_total']:.3f} s")
    return SynthesisResult(
        M0=M0,
        M1=M1 if (is_line or v is not None) else None,
        M2=M2 if (is_line or v is not None) else None,
        I=I_full,
        v=v_axis,
        wavelength=wl,
        z_peak=zp,
        z_mean=ze,
        z_lo=pl,
        z_hi=ph,
        frac_band=fb_map if use_band else None,
        tau=ta,
        info=info,
    )


K_DUMMY = np.zeros((1, 1, 1), dtype=np.float32)
