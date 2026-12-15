"""Response functions R(T) or R(n_e, T) supplied by the user.

A response turns local plasma conditions into an emissivity

    eps = W(n_e, n_H) * R(n_e, T)

where W is the density weight (``weight``) and R is tabulated on log10 axes. The same
object serves spectral lines (CHIANTI contribution functions G(T, n_e) times abundance),
broad-band instrument responses (e.g. DN cm^5 s^-1 pix^-1) or any test response
used to design an instrument.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WEIGHTS = ("ne_nh", "ne2", "ne", "nh", "none")
KINDS = ("line", "band")
OUTSIDE = ("zero", "clamp")


def _axis_info(axis, name):
    """Return (axis float64, uniform, origin, inverse step) for a strictly increasing axis."""
    a = np.asarray(axis, dtype=np.float64).ravel()
    if a.size < 2:
        raise ValueError(f"{name} axis needs at least two points")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} axis must be finite")
    d = np.diff(a)
    if not np.all(d > 0):
        raise ValueError(f"{name} axis must be strictly increasing")
    scale = max(1.0, float(np.max(np.abs(a))))
    # float32-stored axes (IDL/CHIANTI) are uniform only up to a few ULP
    uniform = bool(np.allclose(d, d[0], rtol=1e-4, atol=8 * np.finfo(np.float32).eps * scale))
    return a, uniform, float(a[0]), 1.0 / float(d[0])


@dataclass(frozen=True)
class Response:
    """Tabulated response function.

    Parameters
    ----------
    logT : 1D array, increasing, log10 T [K].
    table : array, shape (n_T,) for R(T) or (n_ne, n_T) for R(n_e, T)
        (``order="T_ne"`` for (n_T, n_ne)). The orientation is never guessed from the
        shape: square tables are common (e.g. 101 x 101 CHIANTI tables).
    logne : 1D array, increasing, log10 n_e [cm^-3]; required for 2D tables.
        R must contain every factor except the density weight W: e.g. for a CHIANTI
        line, R = Ab * G(T, n_e), with the elemental abundance Ab relative to H.
    kind : "line": a spectral line; gives M0, M1, M2 and the spectral cube I(v), and
        needs m_u and the LOS velocity. "band": no spectral dimension (an imager channel,
        a test response); gives M0, plus M1/M2 if a velocity is passed, never a cube.
    weight : density weight W: "ne_nh" (n_e n_H, default), "ne2", "ne", "nh" or "none"
        (the table is already an emissivity per unit volume).
    m_u : mass of the emitting ion in atomic mass units (O: 15.999, Fe: 55.845). Only
        used for the thermal width sigma_th^2 = k_B T / m. Required for kind="line".
    lambda0 : rest wavelength of a line (optional). Only used to return
        ``wavelength = lambda0 * (1 + v/c)`` alongside the velocity axis.
    T_outside, ne_outside : "zero" or "clamp" beyond the table axes. Defaults: R = 0
        outside the T axis (the ion/instrument does not respond), n_e clamped to the edge.
    units : free text with the units of R (e.g. "erg cm3 s-1 sr-1", "DN cm5 s-1 pix-1").
        Metadata only: copied to ``result.info["units"]``, never used in the computation.
    name : free label, copied to ``result.info["response"]``.
    """

    logT: np.ndarray
    table: np.ndarray
    logne: np.ndarray | None = None
    kind: str = "line"
    weight: str = "ne_nh"
    m_u: float | None = None
    lambda0: float | None = None
    T_outside: str = "zero"
    ne_outside: str = "clamp"
    units: str = ""
    name: str = ""
    order: str = "ne_T"
    _lt: tuple = field(init=False, repr=False, compare=False)
    _ln: tuple = field(init=False, repr=False, compare=False)
    _tab: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.weight not in WEIGHTS:
            raise ValueError(f"weight must be one of {WEIGHTS}")
        if self.T_outside not in OUTSIDE or self.ne_outside not in OUTSIDE:
            raise ValueError(f"T_outside / ne_outside must be one of {OUTSIDE}")
        if self.kind == "line" and (self.m_u is None or not (math.isfinite(self.m_u) and self.m_u > 0)):
            raise ValueError("kind='line' needs a finite m_u > 0 (emitter mass in amu)")
        if self.m_u is not None and not (math.isfinite(self.m_u) and self.m_u > 0):
            raise ValueError("m_u must be finite and > 0")
        if self.lambda0 is not None and not (math.isfinite(self.lambda0) and self.lambda0 > 0):
            raise ValueError("lambda0 must be finite and > 0")
        lt = _axis_info(self.logT, "log T")
        tab = np.asarray(self.table, dtype=np.float64)
        if tab.ndim == 1:
            if tab.shape != (lt[0].size,):
                raise ValueError(f"1D table has {tab.size} values, log T axis has {lt[0].size}")
            if self.logne is not None:
                raise ValueError("a 1D table R(T) cannot have a log ne axis")
            tab = tab[None, :]
            ln = (np.zeros(1), True, 0.0, 0.0)
        elif tab.ndim == 2:
            if self.logne is None:
                raise ValueError("a 2D table needs the log ne axis")
            ln = _axis_info(self.logne, "log ne")
            if self.order == "T_ne":
                tab = tab.T
            elif self.order != "ne_T":
                raise ValueError("order must be 'ne_T' or 'T_ne'")
            if tab.shape != (ln[0].size, lt[0].size):
                hint = ""
                if tab.shape == (lt[0].size, ln[0].size):
                    hint = " (is it (n_T, n_ne)? then pass order='T_ne')"
                raise ValueError(
                    f"table shape {tab.shape} != (n_ne, n_T) = ({ln[0].size}, {lt[0].size}){hint}"
                )
        else:
            raise ValueError("table must be 1D (n_T) or 2D (n_ne, n_T)")
        if not np.all(np.isfinite(tab)):
            raise ValueError("table contains NaN or inf")
        if np.any(tab < 0):
            raise ValueError("table has negative values; a response must be >= 0")
        object.__setattr__(self, "_lt", lt)
        object.__setattr__(self, "_ln", ln)
        object.__setattr__(self, "_tab", np.ascontiguousarray(tab, dtype=np.float64))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def line(cls, logT, table, logne=None, *, m_u, lambda0=None, **kw):
        """Spectral line response (velocity cube, moments)."""
        return cls(logT=logT, table=table, logne=logne, kind="line", m_u=m_u, lambda0=lambda0, **kw)

    @classmethod
    def band(cls, logT, table, logne=None, **kw):
        """Broad-band (no spectral dimension) response, e.g. an imager channel."""
        return cls(logT=logT, table=table, logne=logne, kind="band", **kw)

    @classmethod
    def from_chianti_sav(cls, path, *, m_u, abund_dex, lambda0=None, name="", **kw):
        """Read a table made with CHIANTI ``ch_synthetic, /goft`` and saved from IDL as
        ``save, density, temperature, table`` with ``table = fltarr(n_ne, n_T)``.

        CHIANTI's G(T) with /goft does NOT include the elemental abundance nor n_H/n_e,
        so ``abund_dex`` (log10 abundance on the H = 12 scale, e.g. 8.69 for O) is
        required: the table is multiplied by 10^(abund_dex - 12) and the weight is n_e n_H.
        Pass ``abund_dex=None`` only if the saved table already includes the abundance.
        Needs scipy.
        """
        from scipy.io import readsav

        s = readsav(path, python_dict=True)
        # IDL fltarr(n_ne, n_T) is read by scipy as (n_T, n_ne)
        tab = np.asarray(s["table"], dtype=np.float64)
        if abund_dex is not None:
            tab = tab * 10.0 ** (float(abund_dex) - 12.0)
        return cls.line(
            s["temperature"],
            tab,
            s["density"],
            m_u=m_u,
            lambda0=lambda0,
            order="T_ne",
            units=kw.pop("units", "erg cm3 s-1 sr-1"),
            name=name or str(path),
            **kw,
        )

    @classmethod
    def from_bifrost_proto(cls, name, **kw):
        """Instrument response shipped with bifrost-proto (``InstrumentResponseTable``),
        e.g. "aia171", "aia193", "xrt_almed". The weight is taken from the table metadata
        ("G such that local synthetic signal = ne * nH * G" -> weight "ne_nh"); R = 0
        outside both table axes, as in bifrost-proto. Needs bifrost-proto.
        """
        from bifrost_proto.responses import InstrumentResponseTable

        t = InstrumentResponseTable(name)
        meta = getattr(t, "metadata", None) or {}
        definition = str(meta.get("response_definition", "ne * nH * G")).replace(" ", "")
        weights = {"ne*nH*G": "ne_nh", "ne*ne*G": "ne2", "ne^2*G": "ne2", "ne**2*G": "ne2"}
        weight = next((w for key, w in weights.items() if definition.endswith(key)), None)
        if weight is None:
            raise ValueError(f"unrecognised response_definition in {name}: {definition!r}")
        kw.setdefault("T_outside", "zero")
        kw.setdefault("ne_outside", "zero")
        return cls.band(
            t.logt,
            t.table,
            t.logne,
            weight=weight,
            units=meta.get("response_units", ""),
            name=kw.pop("name", name),
            **kw,
        )

    # ------------------------------------------------------------------ helpers
    @property
    def ne_dependent(self):
        return self._tab.shape[0] > 1

    def logT_band(self, frac=1e-3):
        """log T interval where R (interpolated, max over n_e) can exceed frac * max|R|.

        Used to decide where refinement matters. R is linear in log T between nodes and
        bounded there by the interpolated node maxima r_i = max over n_e of |R|, so the band
        runs from where r(log T) first rises above the threshold to where it last falls
        below it: the crossing points inside the segments next to the first and last nodes
        above threshold. Inserting a collinear node does not move them. At an end of the
        table the band stops at the last node, or extends to infinity with
        ``T_outside="clamp"`` (R keeps its end value there)."""
        r = np.max(np.abs(self._tab), axis=0).astype(np.float64)
        lt = np.asarray(self._lt[0], dtype=np.float64)
        n = lt.size
        thr = frac * r.max()
        idx = np.nonzero(r > thr)[0] if r.max() > 0 else np.arange(n)
        if idx.size == 0:
            idx = np.arange(n)
        i0, i1 = int(idx[0]), int(idx[-1])

        def cross(a, b):  # where r crosses thr on the segment from node a (below) to node b (above)
            return float(lt[a] + (thr - r[a]) / (r[b] - r[a]) * (lt[b] - lt[a]))

        clamp = self.T_outside == "clamp"
        lo = cross(i0 - 1, i0) if i0 > 0 else (-np.inf if clamp else float(lt[0]))
        hi = cross(i1 + 1, i1) if i1 < n - 1 else (np.inf if clamp else float(lt[-1]))
        return lo, hi

    def __call__(self, T, ne=None):
        """Evaluate R at (T, ne) with the same interpolation as the synthesis kernel."""
        from ._kernels import eval_response

        T = np.asarray(T, dtype=np.float64)
        ne = np.ones_like(T) if ne is None else np.broadcast_to(np.asarray(ne, dtype=np.float64), T.shape)
        out = np.empty(T.shape)
        eval_response(
            np.log10(np.maximum(T, 1e-300)).ravel(),
            np.log10(np.maximum(ne, 1e-300)).ravel(),
            *self.kernel_args(),
            out.reshape(-1),
        )
        return out

    def kernel_args(self):
        lt, ln = self._lt, self._ln
        return (
            self._tab,
            lt[0],
            lt[1],
            lt[2],
            lt[3],
            ln[0],
            ln[1],
            ln[2],
            ln[3],
            OUTSIDE.index(self.T_outside),
            OUTSIDE.index(self.ne_outside),
        )
