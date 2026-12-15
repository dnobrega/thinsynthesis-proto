"""Fixes from the review of 0.5.0: extreme quantiles inside an opaque sample, and a
refinement band that does not depend on nodes inserted below the threshold."""

import math

import numpy as np
import pytest

import thinsynthesis as ts
from thinsynthesis._kernels import _att_cdf, _att_inv


def slab(tau, n, side, flip, quantiles):
    z = (np.arange(n) + 0.5) / n
    if flip:
        z = z[::-1].copy()
    T = np.full((1, 1, n), 1e6, np.float32)
    al = np.full_like(T, tau / 1e8)  # 1 Mm slab, 0 <= z <= 1
    R = ts.Response.band(np.linspace(4.0, 8.0, 41), np.ones(41), weight="none")
    return ts.synthesize(
        R, T, None, coord=z, dl=np.full(n, 1.0 / n), alpha=al, observer_side=side,
        metrics=True, quantiles=quantiles,
    )  # fmt: skip


# ------------------------------------------------------------- quantiles at the ends
@pytest.mark.parametrize("tau", [1e-6, 0.3, 10.0, 100.0, 745.0, 1e4])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("flip", [False, True])
def test_quantiles_0_and_1_are_the_slab_faces(tau, side, flip):
    """Review: tau = 100 and quantiles=(0, 1) gave [-inf, 1] from above and [0, inf] from
    below, because the inverse took log1p(-1) when the transmission rounded to zero."""
    r = slab(tau, 1, side, flip, (0.0, 1.0))
    assert (r.z_lo[0, 0], r.z_hi[0, 0]) == (0.0, 1.0)


@pytest.mark.parametrize("tau", [10.0, 100.0, 1e4])
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("flip", [False, True])
def test_quantiles_near_the_ends_are_finite_and_ordered(tau, n, side, flip):
    r = slab(tau, n, side, flip, (1e-12, 1 - 1e-12))
    lo, hi = r.z_lo[0, 0], r.z_hi[0, 0]
    assert np.isfinite([lo, hi]).all()
    assert 0.0 <= lo <= hi <= 1.0
    # the emission seen is concentrated next to the observer
    assert (hi > 1 - 1e-6) if side == 1 else (lo < 1e-6)


@pytest.mark.parametrize("d", [0.0, 1e-10, 1e-6, 0.3, 10.0, 100.0, 745.0, 800.0, 1e6])
def test_att_inv_is_bounded_monotone_and_inverts_the_cdf(d):
    F = np.concatenate([[0.0, 1e-300, 1e-12], np.linspace(0, 1, 101)[1:-1], [1 - 1e-12, 1 - 1e-16, 1.0]])
    u = np.array([_att_inv(d, f) for f in F])
    assert u[0] == 0.0 and u[-1] == 1.0
    assert np.all((u >= 0) & (u <= 1)) and np.all(np.diff(u) >= 0)
    if d < 700:  # well conditioned: the cdf brings u back to F
        back = np.array([_att_cdf(d, x) for x in u])
        np.testing.assert_allclose(back, F, rtol=1e-9, atol=1e-12)


def test_att_inv_matches_the_closed_form():
    for d in (0.01, 1.0, 30.0):
        for f in (0.1, 0.5, 0.7, 0.99):
            exact = -math.log(1 - f * (1 - math.exp(-d))) / d
            assert _att_inv(d, f) == pytest.approx(exact, rel=1e-12)


# ------------------------------------------------------------- refinement band
def test_band_is_independent_of_nodes_below_the_threshold():
    """Review: adding the collinear node (5.0005, 0.0005) to [5, 6, 7] -> [0, 1, 0] moved the
    lower band limit from 5 to 5.0005, and M0 of a stress column from 2.45e26 to 4.00e22."""
    T = (10.0 ** np.array([5.0, 5.0004])).reshape(1, 1, 2)
    ne = np.array([1e12, 1e9]).reshape(1, 1, 2)
    out = []
    for axis, table in (([5, 6, 7], [0, 1, 0]), ([5, 5.0005, 6, 7], [0, 0.0005, 1, 0])):
        R = ts.Response.band(axis, table, weight="ne2")
        np.testing.assert_allclose(R.logT_band(), (5.001, 6.999), rtol=1e-12)
        out.append(ts.synthesize(R, T, ne, coord=[0.5, 1.5], refine_dlogT=1e-4).M0.item())
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12)
    # the whole column is below the threshold: it does not trigger refinement
    np.testing.assert_allclose(
        out[0],
        ts.synthesize(
            ts.Response.band([5, 6, 7], [0, 1, 0], weight="ne2"), T, ne, coord=[0.5, 1.5], refine=False
        ).M0.item(),
        rtol=1e-12,
    )


@pytest.mark.parametrize("seed", range(10))
def test_band_does_not_move_when_collinear_nodes_are_inserted(seed):
    rng = np.random.default_rng(seed)
    lt = np.sort(rng.uniform(4, 8, 12))
    r = rng.uniform(0, 1, 12) * (rng.uniform(size=12) > 0.4)
    R = ts.Response.band(lt, r, weight="none")
    frac = rng.choice([1e-3, 0.1, 0.5])
    lo, hi = R.logT_band(frac)
    # insert a node inside every segment, on the interpolant
    w = rng.uniform(0.05, 0.95, lt.size - 1)
    lt2 = np.sort(np.concatenate([lt, lt[:-1] + w * np.diff(lt)]))
    R2 = ts.Response.band(lt2, np.interp(lt2, lt, r), weight="none")
    np.testing.assert_allclose(R2.logT_band(frac), (lo, hi), rtol=1e-12, atol=1e-12)
    # outside the band R stays at or below the threshold
    x = np.linspace(lt[0], lt[-1], 4001)
    y = np.interp(x, lt, r)
    assert np.all(y[(x < lo) | (x > hi)] <= frac * r.max() * (1 + 1e-12))


def test_band_ends_follow_the_table_policy():
    R = ts.Response.band([5, 6, 7], [2, 2, 0], weight="none")
    assert R.logT_band() == pytest.approx((5.0, 6.999), rel=1e-12)
    R = ts.Response.band([5, 6, 7], [2, 2, 0], weight="none", T_outside="clamp")
    assert R.logT_band()[0] == -np.inf
