"""Fixes from the review of 0.4.1: contribution metrics with absorption inside a sample,
refinement trigger independent of how R is tabulated, geometry/metadata validation,
traceability."""

import math
import warnings

import numpy as np
import pytest

import thinsynthesis as ts


def flat(lT=(4.0, 8.0)):
    return ts.Response.band(np.linspace(*lT, 41), np.ones(41), weight="none")


def slab_metrics(tau, n, side, flip, band):
    z = (np.arange(n) + 0.5) / n
    if flip:
        z = z[::-1].copy()
    T = np.full((1, 1, n), 1e6, np.float32)
    al = np.full_like(T, tau / 1e8)  # 1 Mm slab
    r = ts.synthesize(
        flat(), T, None, coord=z, dl=np.full(n, 1.0 / n), alpha=al, observer_side=side,
        metrics=True, quantiles=(0.05, 0.95), z_band=band,
    )  # fmt: skip
    return r


def exact(tau, side):
    """Uniform slab 0 <= z <= 1: contribution density ∝ exp(-tau u), u from the observer."""
    m = 1 / tau - 1 / math.expm1(tau)
    inv = lambda F: -math.log1p(F * math.expm1(-tau)) / tau  # noqa: E731
    if side == 1:
        return 1 - m, (1 - inv(0.95), 1 - inv(0.05)), -math.expm1(-0.1 * tau) / -math.expm1(-tau)
    return m, (inv(0.05), inv(0.95)), -math.expm1(-0.1 * tau) / -math.expm1(-tau)


@pytest.mark.parametrize("tau", [1e-6, 0.3, 10.0, 200.0])
@pytest.mark.parametrize("n", [1, 2, 10])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("flip", [False, True])
def test_metrics_of_an_absorbing_slab_are_exact(tau, n, side, flip):
    """Review: with tau = 10 the metrics were those of a thin slab (z_mean 0.5, quantiles
    [0.05, 0.95], 10 % in the last tenth); the solution is 0.90005, [0.70051, 0.99487],
    0.63215, for any number of cells, either observer and either coordinate direction."""
    band = (0.9, 1.0) if side == 1 else (0.0, 0.1)
    r = slab_metrics(tau, n, side, flip, band)
    zm, (q1, q2), fr = exact(tau, side)
    np.testing.assert_allclose(r.tau[0, 0], tau, rtol=1e-5)
    np.testing.assert_allclose(r.z_mean[0, 0], zm, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose([r.z_lo[0, 0], r.z_hi[0, 0]], [q1, q2], rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(r.frac_band[0, 0], fr, rtol=2e-5, atol=1e-6)


def test_review_numbers_for_tau_10():
    r = slab_metrics(10.0, 1, 1, False, (0.9, 1.0))
    assert r.z_mean[0, 0] == pytest.approx(0.90005, abs=1e-5)
    assert r.z_lo[0, 0] == pytest.approx(0.70051, abs=1e-5)
    assert r.z_hi[0, 0] == pytest.approx(0.99487, abs=1e-5)
    assert r.frac_band[0, 0] == pytest.approx(0.63215, abs=1e-5)


# ------------------------------------------------------------- refinement trigger
def test_refinement_does_not_depend_on_collinear_nodes():
    """Review: the same triangular R(T) tabulated as [5,6,7] or [5,5.5,6,7] gave
    9.00e25 and 4.47e26, because the band was reduced to the nodes above threshold."""
    T = np.array([1e5, 10**5.9]).reshape(1, 1, 2)
    ne = np.array([1e10, 1e9]).reshape(1, 1, 2)
    out = []
    for axis, table in (([5, 6, 7], [0, 1, 0]), ([5, 5.5, 6, 7], [0, 0.5, 1, 0])):
        R = ts.Response.band(axis, table, weight="ne2")
        np.testing.assert_allclose(R.logT_band(), (5.001, 6.999), rtol=1e-12)  # threshold crossings
        out.append(ts.synthesize(R, T, ne, coord=[0.5, 1.5], refine_dlogT=0.03, n_sub_max=16).M0.item())
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12)
    np.testing.assert_allclose(out[0], 4.47e26, rtol=1e-2)


def test_band_with_clamp_extends_to_infinity():
    R = ts.Response.band([5, 6, 7], [1, 1, 0], weight="none", T_outside="clamp")
    assert R.logT_band() == pytest.approx((-np.inf, 6.999), rel=1e-12)
    R = ts.Response.band([5, 6, 7], [0, 1, 1], weight="none", T_outside="clamp")
    assert R.logT_band() == pytest.approx((5.001, np.inf), rel=1e-12)
    R = ts.Response.band([5, 6, 7], [0, 1, 1], weight="none")  # zero outside: table end
    assert R.logT_band() == pytest.approx((5.001, 7.0), rel=1e-12)


# ------------------------------------------------------------- validation
@pytest.mark.parametrize("bad", [np.inf, -195.0, 0.0, np.nan])
def test_lambda0_must_be_finite_and_positive(bad):
    with pytest.raises(ValueError, match="lambda0"):
        ts.Response.line([5, 6], [1, 1], m_u=16.0, lambda0=bad)


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1.0])
def test_m_u_must_be_finite_and_positive(bad):
    with pytest.raises(ValueError, match="m_u"):
        ts.Response.line([5, 6], [1, 1], m_u=bad)


def test_response_axes_must_be_finite():
    with pytest.raises(ValueError, match="finite"):
        ts.Response.band([5, np.inf], [1, 1])
    with pytest.raises(ValueError, match="finite"):
        ts.Response.band([5, 6], [[1, 1], [1, 1]], [8, np.inf])


def test_coord_and_grph_must_be_finite():
    T = np.full((1, 1, 2), 1e6, np.float32)
    with pytest.raises(ValueError, match="coord must be finite"):
        ts.synthesize(flat(), T, None, coord=[0.0, np.inf], dl=[1.0, 1.0])
    R = ts.Response.band(np.linspace(4, 8, 41), np.ones(41), weight="nh")
    with pytest.raises(ValueError, match="grph"):
        ts.synthesize(R, T, None, rho=T, grph=np.inf, coord=[0.5, 1.5])


def test_opacity_wavelength_far_from_lambda0_warns():
    n = np.ones((1, 1, 2), np.float32)
    R = ts.Response.line([5, 7], [1, 1], m_u=56.0, lambda0=195.119, weight="ne2")
    kw = {"coord": [0.5, 1.5], "cube": False}
    with pytest.warns(UserWarning, match="lambda0"):
        ts.synthesize(R, n * 1e6, n, n * 0, opacity=ts.Opacity.bf_h_he(304.0, n_HI=n, n_HeI=n), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op = ts.Opacity.bf_h_he(195.12, n_HI=n, n_HeI=n, n_HeII=n)
        ts.synthesize(R, n * 1e6, n, n * 0, opacity=op, **kw)


# ------------------------------------------------------------- traceability
def test_info_records_the_run_options(tmp_path):
    n = np.ones((1, 1, 3), np.float32)
    R = ts.Response.line([5, 7], [1, 1], m_u=56.0, lambda0=195.119, weight="ne2")
    r = ts.synthesize(R, n * 1e6, n, n * 0, coord=[0.5, 1.5, 2.5], dv=2.0, v_range=(-50, 50), n_sub_max=4)
    for k, v in {
        "dv": 2.0,
        "profile": "bin",
        "k_sigma": 5.0,
        "n_sub_max": 4,
        "refine": True,
        "v_range": "-50.0,50.0",
    }.items():
        assert r.info[k] == v
    assert "absorbers: slope-limited" in r.info["subcell_profile"]
    h5py = pytest.importorskip("h5py")
    from thinsynthesis.io import save_hdf5

    save_hdf5(tmp_path / "r.h5", r)
    with h5py.File(tmp_path / "r.h5") as f:
        assert f.attrs["compression"].startswith("shuffle+")
        assert f.attrs["dv"] == 2.0
