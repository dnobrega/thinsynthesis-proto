"""Synthetic atmospheres with exact solutions.

Conventions under test: observer at the + end of the LOS axis, Doppler v_D = -u
(positive = redshift) for both the cube and M1; cell-centred integration where every
cell contributes eps*dl with its own width, refined or not.
"""

import numpy as np
import pytest
from helpers import DZ_MM, NLOS, M0_iso, box, const_line, sigma_th2, zcoord

import thinsynthesis as ts

XI = 10.0


@pytest.mark.parametrize("los", ["x", "y", "z"])
@pytest.mark.parametrize("refine", [False, True])
def test_isothermal_moments(los, refine):
    T0, ne0, u0 = 10**5.9, 1e9, 20.0
    T, ne, nh, v = box(los, np.full(NLOS, T0), ne0, u0)
    r = ts.synthesize(
        const_line(), T, ne, v, nh=nh, los=los, coord=zcoord(), xi=XI, refine=refine, refine_dlogT=1e-6
    )
    np.testing.assert_allclose(r.M0, M0_iso(ne0), rtol=1e-5)
    np.testing.assert_allclose(r.M1, -u0, atol=1e-4)
    np.testing.assert_allclose(r.M2, np.sqrt(sigma_th2(T0) + XI**2), rtol=1e-5)
    # moments of the cube agree with the analytic ones
    Iv, vv = r.I.astype(np.float64), r.v.astype(np.float64)
    m0c = np.trapezoid(Iv, vv, axis=-1)
    np.testing.assert_allclose(m0c, r.M0, rtol=1e-5)
    np.testing.assert_allclose(np.trapezoid(Iv * vv, vv, axis=-1) / m0c, r.M1, atol=1e-3)


@pytest.mark.parametrize("u0", [+30.0, -30.0])
@pytest.mark.parametrize("side", [+1, -1])
def test_cube_and_M1_same_doppler_convention(u0, side):
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, u0)
    r = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord(), observer_side=side)
    expected = -side * u0
    assert abs(r.v[np.argmax(r.I[0, 0])] - expected) <= 1.0
    assert abs(r.M1[0, 0] - expected) < 1e-4


def test_dynamic_range_float32():
    ne_pix = np.array([[1e7, 1e9], [1e10, 1e12], [1e8, 1e11]])
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), ne_pix, 5.0)
    r = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord())
    assert r.M0.dtype == np.float32 and r.I.dtype == np.float32
    np.testing.assert_allclose(r.M0, M0_iso(ne_pix), rtol=1e-5)
    np.testing.assert_allclose(np.diff(r.v.astype(np.float64)), 1.0, rtol=1e-6)


@pytest.mark.parametrize("refine", [False, True])
def test_exponential_temperature_column(refine):
    """T = Ta exp(z/H): log-linear refinement is exact inside the box."""
    z = zcoord()
    L = z[-1] - z[0]
    H = L / np.log(10.0)  # one decade over the column
    Ta = 10**5.5
    Tc = Ta * np.exp(z / H)
    T, ne, nh, v = box("z", Tc, 1e9, -12.0)
    r = ts.synthesize(
        const_line(),
        T,
        ne,
        v,
        nh=nh,
        coord=z,
        xi=XI,
        cube=False,
        refine=refine,
        refine_dlogT=1e-3,
        n_sub_max=8,
    )
    if refine:  # exact interior + constant outer half cells
        intT = Ta * H * (np.exp(z[-1] / H) - 1.0) + 0.5 * DZ_MM * (Tc[0] + Tc[-1])
    else:
        intT = Tc.sum() * DZ_MM
    meanT = intT / (NLOS * DZ_MM)
    np.testing.assert_allclose(r.M0, M0_iso(1e9), rtol=1e-5)
    np.testing.assert_allclose(r.M1, 12.0, atol=1e-4)
    np.testing.assert_allclose(r.M2, np.sqrt(sigma_th2(meanT) + XI**2), rtol=2e-4)


@pytest.mark.parametrize("refine", [False, True])
def test_decreasing_coordinate(refine):
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 7.0)
    r = ts.synthesize(
        const_line(),
        T,
        ne,
        v,
        nh=nh,
        coord=zcoord(decreasing=True),
        refine=refine,
        refine_dlogT=1e-6,
        metrics=True,
    )
    np.testing.assert_allclose(r.M0, M0_iso(1e9), rtol=1e-5)
    np.testing.assert_allclose(r.M1, -7.0, atol=1e-4)
    np.testing.assert_allclose(r.z_mean, 0.5 * (NLOS - 1) * DZ_MM, rtol=1e-5)


@pytest.mark.parametrize("decreasing", [False, True])
def test_metrics_isothermal(decreasing):
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 0.0)
    L = NLOS * DZ_MM
    zb = (1.0, 2.5)
    r = ts.synthesize(
        const_line(),
        T,
        ne,
        v,
        nh=nh,
        coord=zcoord(decreasing=decreasing),
        cube=False,
        metrics=True,
        z_band=zb,
        quantiles=(0.1, 0.9),
    )
    z_lo = -0.5 * DZ_MM
    np.testing.assert_allclose(r.z_mean, z_lo + 0.5 * L, rtol=1e-5)
    np.testing.assert_allclose(r.z_lo, z_lo + 0.1 * L, rtol=1e-5)
    np.testing.assert_allclose(r.z_hi, z_lo + 0.9 * L, rtol=1e-5)
    np.testing.assert_allclose(r.frac_band, (zb[1] - zb[0]) / L, rtol=1e-5)


@pytest.mark.parametrize("dv", [1.0, 40.0])
def test_bin_profile_conserves_flux(dv):
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 3.3)
    r = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord(), dv=dv, profile="bin")
    np.testing.assert_allclose(r.I.sum(-1) * dv, r.M0, rtol=1e-5)


def test_wavelength_axis():
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 0.0)
    r = ts.synthesize(const_line(lambda0=171.073), T, ne, v, nh=nh, coord=zcoord())
    np.testing.assert_allclose(r.wavelength, 171.073 * (1 + r.v.astype(np.float64) / 299792.458), rtol=1e-12)


@pytest.mark.parametrize(
    "weight, W",
    [
        ("ne_nh", lambda ne: 0.85 * ne * ne),
        ("ne2", lambda ne: ne * ne),
        ("ne", lambda ne: ne),
        ("nh", lambda ne: 0.85 * ne),
        ("none", lambda ne: 1.0),
    ],
)
def test_band_response_and_weights(weight, W):
    """Broad-band response R(T): only maps, no velocity needed."""
    lT = np.linspace(4.0, 7.0, 61)
    R = ts.Response.band(lT, np.full(lT.size, 3e-27), weight=weight, units="DN cm5 s-1 pix-1")
    T, ne, nh, _ = box("z", np.full(NLOS, 10**6), 1e9, 0.0)
    r = ts.synthesize(R, T, ne, nh=nh, coord=zcoord())
    assert r.I is None and r.M1 is None
    np.testing.assert_allclose(r.M0, W(1e9) * 3e-27 * NLOS * DZ_MM * 1e8, rtol=1e-5)


def test_nh_from_rho():
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 0.0)
    grph = 2.2726e-24
    r1 = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord(), cube=False)
    r2 = ts.synthesize(
        const_line(), T, ne, v, rho=nh * np.float32(grph), grph=grph, coord=zcoord(), cube=False
    )
    np.testing.assert_allclose(r2.M0, r1.M0, rtol=1e-6)
    assert ts.grph_from_abundances(
        [12.00, 10.93, 8.43, 7.83, 8.69, 7.93, 6.24, 7.60, 6.45, 7.51, 7.12, 5.03, 6.34, 5.64, 7.50, 6.22],
        [
            1.01,
            4.00,
            12.01,
            14.01,
            16.00,
            20.18,
            23.00,
            24.32,
            26.97,
            28.06,
            32.06,
            39.10,
            40.08,
            52.01,
            55.85,
            58.69,
        ],
    ) == pytest.approx(2.2726e-24, rel=1e-4)


def test_input_validation():
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 0.0)
    R = const_line()
    with pytest.raises(ValueError, match="velocity"):
        ts.synthesize(R, T, ne, nh=nh, coord=zcoord())
    with pytest.raises(ValueError, match="nh or rho"):
        ts.synthesize(R, T, ne, v, coord=zcoord())
    with pytest.raises(ValueError, match="monotonic"):
        z = zcoord()
        z[10] = z[5]
        ts.synthesize(R, T, ne, v, nh=nh, coord=z)
    with pytest.raises(ValueError, match="shape"):
        ts.synthesize(R, T, ne[:, :1], v, nh=nh, coord=zcoord())
    with pytest.raises(ValueError, match="m_u"):
        ts.Response.line(np.linspace(4, 7, 10), np.ones(10), m_u=None)


@pytest.mark.parametrize("order", ["C", "F"])
def test_crop_keeps_flux_and_layout(order):
    T, ne, nh, v = box("z", np.full(NLOS, 10**5.9), 1e9, 3.0, order=order)
    full = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord(), v_range=(-300, 300))
    crop = ts.synthesize(const_line(), T, ne, v, nh=nh, coord=zcoord(), v_range=(-300, 300), crop_rel=1e-6)
    assert crop.v.size < full.v.size
    np.testing.assert_allclose(crop.I.sum(-1), full.I.sum(-1), rtol=1e-5)
    if order == "F":
        assert crop.I.flags.f_contiguous
