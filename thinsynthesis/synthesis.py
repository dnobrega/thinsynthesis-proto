"""Optically thin synthesis along a Cartesian line of sight."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from timeit import default_timer as timer

import numba
import numpy as np

from . import _kernels as K
from .constants import AMU_G, C_KMS, K_B_CGS, LENGTH_UNITS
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
    wavelength : (nv,) lambda0 * (1 + v/c), in the units of lambda0, if it was given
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
    nh=None,
    rho=None,
    grph=None,
    alpha=None,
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
    profile="sample",
    eps_cut_rel=1e-8,
    crop_rel=None,
    # refinement
    refine=True,
    refine_dlogT=0.05,
    n_sub_max=8,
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
    ne : electron density [cm^-3]
    v  : velocity component along the LOS axis [km/s] (needed for kind='line')
    nh : hydrogen density [cm^-3], or give ``rho`` [g cm^-3] and ``grph`` [g per H atom]
         instead (n_H = rho/grph, computed on the fly). Needed by weights 'ne_nh' and 'nh'.
    alpha : optional absorption coefficient [cm^-1] (grey continuum, experimental)

    Geometry
    --------
    los   : 'x' | 'y' | 'z' or axis index of the LOS in the arrays
    coord : 1D cell-centre coordinates along the LOS (strictly monotonic), in length_unit
    dl    : 1D cell widths along the LOS (default |gradient(coord)|), in length_unit
    length_unit : 'cm', 'km' or 'Mm' (bifrost-proto uses Mm)
    observer_side : +1 the observer is at the + end of the LOS axis (e.g. above the box for
        LOS z with z upwards), -1 at the - end. Doppler v_D = -observer_side * v.
    periodic : neighbours wrap around in the refinement (default: True for x/y, False for z)

    Spectral options (kind='line')
    ----------------
    cube : compute I(v) (False: only moments, much faster)
    dv, v_range : velocity bin [km/s] and optional (vmin, vmax); by default the range
        covers every cell inside the response temperature band
    xi, instr : non-thermal and instrumental Gaussian widths (1-sigma) [km/s]
    profile : 'sample' (Gaussian at bin centres) or 'bin' (integrated over each bin)
    eps_cut_rel : contributions below this fraction of the column maximum are skipped
        in the cube (never in the moments)
    crop_rel : e.g. 1e-6 -> drop the velocity bins at both ends where max_xy I < crop_rel *
        max(I). Returns a view (no copy); with F order the view stays F-contiguous.

    Refinement
    ----------
    refine : split cells where log10 T jumps by more than refine_dlogT between neighbours
        (and the jump overlaps the response band), into up to n_sub_max sub-cells with
        log-linear T, n_e, n_H, alpha and linear v. Each cell keeps its own width, so the
        integral equals the plain cell-centred sum when the fields are smooth.

    Metrics
    -------
    metrics : True -> z_peak (max contribution per unit length), z_mean (weighted),
        z_lo / z_hi (``quantiles`` of the cumulative contribution, interpolated inside cells)
        and frac_band (fraction of M0 coming from ``z_band`` = (z1, z2))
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
            if grph is None or not grph > 0:
                raise ValueError("rho needs grph (mean mass per hydrogen atom, g)")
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
    d = np.diff(ll)
    if nlos > 1 and not (np.all(d > 0) or np.all(d < 0)):
        raise ValueError("coord must be strictly monotonic")
    dl = np.abs(np.gradient(ll)) if dl is None and nlos > 1 else np.asarray(dl, dtype=np.float64).ravel()
    if dl.size != nlos or not np.all(np.isfinite(dl)) or np.any(dl <= 0):
        raise ValueError("dl must have the LOS length and be finite and > 0")
    if periodic is None:
        periodic = ax != 2
    dirn = 1.0 if (nlos < 2 or d[0] > 0) else -1.0
    dist_next = np.ones(nlos)
    dist_next[:-1] = np.abs(d)
    if periodic:
        dist_next[-1] = 0.5 * (dl[-1] + dl[0])
    obs_rev = observer_side * dirn > 0  # observer nearest to the last index

    # ---- layout: (row, other, los) with row = transverse axis with the largest stride
    tr = [a for a in range(3) if a != ax]
    st = T.strides
    row, other = (tr[0], tr[1]) if abs(st[tr[0]]) >= abs(st[tr[1]]) else (tr[1], tr[0])
    perm = (row, other, ax)
    P = lambda a: np.transpose(a, perm) if a is not None else K_DUMMY
    Tp, NEp = P(T), P(ne)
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

    # ---- velocity axis
    do_cube = bool(cube) and is_line
    t_v = timer()
    if do_cube:
        if v_range is None:
            vmn = np.empty(n1)
            vmx = np.empty(n1)
            K.velocity_range(
                Tp, P(v), vsign, lTlo, lThi, a_th, beta, float(k_sigma), bool(periodic), vmn, vmx
            )
            lo, hi = float(np.min(vmn)), float(np.max(vmx))
            if not (math.isfinite(lo) and math.isfinite(hi)):
                lo, hi = -dv, dv
        else:
            lo, hi = map(float, v_range)
        vmin = math.floor(lo / dv) * dv
        nv = round((math.ceil(hi / dv) * dv - vmin) / dv) + 1
        v_axis = (vmin + dv * np.arange(nv)).astype(np.float32)
        I_full = np.empty(tshape + (nv,), dtype=np.float32, order=order)
        I_view = np.transpose(I_full, tperm + (2,))
        cube_v_inner = abs(I_view.strides[2]) <= abs(I_view.strides[1])
    else:
        vmin, v_axis, I_full = 0.0, None, None
        I_view = np.empty((1, 1, 1), dtype=np.float32)
        cube_v_inner = True
    t_v = timer() - t_v

    M0v, M0 = new_map()
    M1v, M1 = new_map()
    M2v, M2 = new_map()
    zpv, zp = new_map(metrics)
    zev, ze = new_map(metrics)
    plv, pl = new_map(metrics)
    phv, ph = new_map(metrics)
    fbv, fb = new_map(metrics)
    tav, ta = new_map(alpha is not None)
    use_band = bool(metrics) and z_band is not None
    z1, z2 = (float(z_band[0]), float(z_band[1])) if use_band else (0.0, 0.0)

    t_k = timer()
    K.synth_kernel(
        Tp,
        NEp,
        P(nh_arr),
        P(v),
        P(alpha),
        nh_arr is not None,
        v is not None,
        alpha is not None,
        nh_scale,
        WEIGHTS.index(response.weight),
        ll,
        dl,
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
        float(vmin),
        float(dv),
        float(k_sigma),
        profile == "bin",
        float(eps_cut_rel),
        bool(cube_v_inner),
        bool(metrics),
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
        numba.get_num_threads(),
    )
    t_k = timer() - t_k

    if do_cube and crop_rel:
        mx = I_full.max(axis=(0, 1))
        keep = mx > float(crop_rel) * mx.max()
        if np.any(keep):
            i0 = int(np.argmax(keep))
            i1 = nv - int(np.argmax(keep[::-1]))
            I_full, v_axis = I_full[..., i0:i1], v_axis[i0:i1]
    wl = None
    if do_cube and response.lambda0:
        wl = (response.lambda0 * (1.0 + v_axis.astype(np.float64) / C_KMS)).astype(np.float64)
    info = {
        "response": response.name,
        "kind": response.kind,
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
        frac_band=fb if use_band else None,
        tau=ta,
        info=info,
    )


K_DUMMY = np.zeros((1, 1, 1), dtype=np.float32)
