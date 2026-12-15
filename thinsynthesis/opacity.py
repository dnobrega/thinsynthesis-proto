"""Continuum absorbers along the line of sight.

alpha(s) = sum_i n_i(s) sigma_i  [cm^-1],   tau = int alpha ds,

with n_i the absorber populations [cm^-3] and sigma_i [cm^2] evaluated once, outside
Numba, at one reference wavelength per synthesis. The populations are combined inside the
kernel, column by column, so no 3D opacity array is built.

Bound-free cross sections of the ground states of H I, He I and He II follow the
analytic fits of Verner, Ferland, Korista & Yakovlev (1996, ApJ 465, 487), eq. (1) and
table 1 (the He I fit is based on the absolute measurements of Samson et al. 1994):

    sigma(E) = sigma0 F(y),  F = [(x - 1)^2 + yw^2] y^(P/2 - 5.5) (1 + sqrt(y/ya))^(-P),
    x = E/E0 - y0,  y = sqrt(x^2 + y1^2),  for E_th <= E <= 50 keV, and 0 below E_th.

Only these three ground-state continua are included: no other continua, no line opacity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

HC_EV_A = 12398.419843320026  # h c [eV Angstrom]
MB_CM2 = 1.0e-18  # 1 megabarn [cm^2]
E_MAX_EV = 5.0e4  # upper limit of the Verner fits

# species: (E_th [eV], E0 [eV], sigma0 [Mb], ya, P, yw, y0, y1)
VERNER96 = {
    "HI": (13.60, 0.4298, 54750.0, 32.88, 2.963, 0.0, 0.0, 0.0),
    "HeI": (24.59, 13.61, 949.2, 1.469, 3.188, 2.039, 0.4434, 2.136),
    "HeII": (54.42, 1.720, 13690.0, 32.88, 2.963, 0.0, 0.0, 0.0),
}
SPECIES = tuple(VERNER96)


def edge_wavelength_A(species):
    """Ionisation edge [Angstrom] of a species (from the rounded Verner thresholds)."""
    return HC_EV_A / VERNER96[species][0]


def sigma_bf_cm2(wavelength_A, species):
    """Ground-state photoionisation cross section [cm^2] of ``species`` ("HI", "HeI",
    "HeII") at ``wavelength_A`` [Angstrom]; 0 below the threshold energy."""
    if species not in VERNER96:
        raise ValueError(f"unknown species {species!r}; use one of {SPECIES}")
    lam = float(wavelength_A)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError("wavelength_A must be finite and positive")
    eth, e0, sigma0, ya, p, yw, y0, y1 = VERNER96[species]
    energy = HC_EV_A / lam
    if energy > E_MAX_EV:
        raise ValueError(f"photon energy {energy:.4g} eV is above the range of the fit (50 keV)")
    if energy < eth:
        return 0.0
    x = energy / e0 - y0
    y = math.hypot(x, y1)
    return (
        MB_CM2 * sigma0 * ((x - 1.0) ** 2 + yw**2) * y ** (0.5 * p - 5.5) * (1.0 + math.sqrt(y / ya)) ** (-p)
    )


@dataclass(frozen=True, eq=False)
class Opacity:
    """Absorbers for ``synthesize(..., opacity=...)``: up to three 3D populations
    [cm^-3] with their cross sections [cm^2], alpha = sum_i n_i sigma_i.

    Build it with ``Opacity.bf_h_he`` (H I, He I, He II photoionisation at one wavelength)
    or ``Opacity.grey`` (a given alpha [cm^-1]). Only absorbers with sigma > 0 are kept,
    so their populations are the only arrays the kernel reads.
    """

    populations: tuple
    sigma_cm2: tuple
    species: tuple
    model: str
    wavelength_A: float | None = None
    omitted: tuple = ()
    _all_sigma: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if not (len(self.populations) == len(self.sigma_cm2) == len(self.species)):
            raise ValueError("populations, sigma_cm2 and species must have the same length")
        if len(self.populations) > 3:
            raise ValueError("at most three absorbers")
        for name, pop in zip(self.species, self.populations):
            if pop is None:
                raise ValueError(f"the population of {name} is None")
        for name, sig in zip(self.species, self.sigma_cm2):
            if not (math.isfinite(sig) and sig > 0.0):
                raise ValueError(f"sigma of {name} must be finite and > 0")

    @classmethod
    def bf_h_he(cls, wavelength_A, *, n_HI=None, n_HeI=None, n_HeII=None, omit=()):
        """Photoionisation of the ground states of H I, He I and He II at ``wavelength_A``
        [Angstrom] (Verner et al. 1996).

        Every species with sigma > 0 at this wavelength needs its population, or must be
        listed in ``omit`` (e.g. ``omit=("HeI", "HeII")`` for an H I-only calculation), so
        an H-only result is never mistaken for H + He. Populations of species with
        sigma = 0 (e.g. He II above 227.8 A) are accepted and ignored.

        For Bifrost runs with non-equilibrium H and He, bifrost-proto gives n_HI = ``n1``
        (H ground level), n_HeI = ``nhe1`` and n_HeII = ``nhe2`` in cm^-3.
        """
        omit = tuple(omit)
        unknown = [o for o in omit if o not in VERNER96]
        if unknown:
            raise ValueError(f"unknown species in omit: {unknown}; use {SPECIES}")
        given = {"HI": n_HI, "HeI": n_HeI, "HeII": n_HeII}
        sig = {sp: sigma_bf_cm2(wavelength_A, sp) for sp in SPECIES}
        pops, sigs, names = [], [], []
        for sp in SPECIES:
            if sp in omit:
                if given[sp] is not None:
                    raise ValueError(f"{sp} is both given and listed in omit")
                continue
            if sig[sp] == 0.0:
                continue
            if given[sp] is None:
                raise ValueError(
                    f"sigma({sp}) = {sig[sp]:.4g} cm^2 at {float(wavelength_A)} A: give n_{sp} "
                    f"or list '{sp}' in omit"
                )
            pops.append(given[sp])
            sigs.append(sig[sp])
            names.append(sp)
        return cls(
            populations=tuple(pops),
            sigma_cm2=tuple(sigs),
            species=tuple(names),
            model="bf_h_he_verner96",
            wavelength_A=float(wavelength_A),
            omitted=omit,
            _all_sigma=sig,
        )

    @classmethod
    def grey(cls, alpha):
        """A given absorption coefficient alpha [cm^-1] (sigma = 1)."""
        return cls(populations=(alpha,), sigma_cm2=(1.0,), species=("alpha",), model="grey")

    def info(self):
        """Scalar metadata (HDF5-attribute friendly) for ``SynthesisResult.info``."""
        d = {"opacity_model": self.model, "opacity_species": ",".join(self.species)}
        if self.wavelength_A is not None:
            d["opacity_wavelength_A"] = self.wavelength_A
        for sp, s in (self._all_sigma or dict(zip(self.species, self.sigma_cm2))).items():
            if sp != "alpha":
                d[f"opacity_sigma_{sp}_cm2"] = float(s)
        if self.omitted:
            d["opacity_omitted"] = ",".join(self.omitted)
        return d
