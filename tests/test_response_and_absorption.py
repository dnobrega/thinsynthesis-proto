import numpy as np
import pytest

import thinsynthesis as ts
from helpers import DZ_MM, NLOS, box, zcoord


def linear_table(n_ne=21, n_T=41):
    ln = np.linspace(8.0, 10.0, n_ne)
    lT = np.linspace(5.0, 7.0, n_T)
    G = 1e-26 * (1 + 0.1 * (ln[:, None] - 9)) * (1 + 0.5 * (lT[None, :] - 6))
    return ln, lT, G


def G_exact(ln, lT):
    return 1e-26 * (1 + 0.1 * (ln - 9)) * (1 + 0.5 * (lT - 6))


def test_evaluation_inside_and_policies():
    ln, lT, G = linear_table()
    R = ts.Response.band(lT, G, ln)
    np.testing.assert_allclose(R(10**6.37, 10**9.21), G_exact(9.21, 6.37), rtol=1e-12)
    assert R(10**4.5, 1e9) == 0 and R(10**7.5, 1e9) == 0  # T outside -> 0
    np.testing.assert_allclose(R(10**6.2, 1e6), G_exact(8.0, 6.2))  # ne clamped
    np.testing.assert_allclose(R(10**6.2, 1e12), G_exact(10.0, 6.2))
    np.testing.assert_allclose(R(1e5, 1e9), G_exact(9.0, 5.0), rtol=1e-6)  # exact edge kept
    Rc = ts.Response.band(lT, G, ln, T_outside="clamp", ne_outside="zero")
    np.testing.assert_allclose(Rc(10**7.5, 1e9), G_exact(9.0, 7.0))
    assert Rc(10**6.2, 1e6) == 0


def test_nonuniform_axes_are_supported():
    ln, lT, G = linear_table()
    lT_nu = np.concatenate([np.linspace(5.0, 5.8, 5), np.linspace(5.85, 7.0, 30)])
    ln_nu = np.concatenate([np.linspace(8.0, 8.5, 3), np.linspace(8.6, 10.0, 15)])
    Gnu = G_exact(ln_nu[:, None], lT_nu[None, :])
    R = ts.Response.band(lT_nu, Gnu, ln_nu)
    assert not R._lt[1] and not R._ln[1]
    for t, n in [(5.33, 8.1), (6.71, 9.97), (5.0, 8.0), (7.0, 10.0)]:
        np.testing.assert_allclose(R(10**t, 10**n), G_exact(n, t), rtol=1e-10)


def test_one_dimensional_table():
    lT = np.linspace(5, 7, 11)
    R = ts.Response.band(lT, 2.0 * lT)
    np.testing.assert_allclose(R(10**6.25, 1e3), 12.5)
    assert not R.ne_dependent


def test_square_table_orientation_is_explicit():
    ln, lT, G = linear_table(n_ne=21, n_T=21)
    a = ts.Response.band(lT, G, ln)
    b = ts.Response.band(lT, G.T, ln, order="T_ne")
    c = ts.Response.band(lT, G.T, ln)  # wrong, not guessed
    x = (10**6.3, 10**9.6)
    assert a(*x) == b(*x)
    assert not np.isclose(c(*x), a(*x), rtol=1e-3, atol=0)


def test_table_errors():
    ln, lT, G = linear_table()
    with pytest.raises(ValueError, match="T_ne"):
        ts.Response.band(lT, G.T, ln)
    with pytest.raises(ValueError, match="increasing"):
        ts.Response.band(lT[::-1], G, ln)
    with pytest.raises(ValueError, match="NaN"):
        G2 = G.copy()
        G2[0, 0] = np.nan
        ts.Response.band(lT, G2, ln)
    with pytest.raises(ValueError, match="log ne"):
        ts.Response.band(lT, G)


# ------------------------------------------------------------------ absorption
def _slab(alpha_cm):
    T, ne, nh, v = box("z", np.full(NLOS, 10**6), 1e9, 0.0)
    R = ts.Response.band(np.linspace(5, 7, 21), np.full(21, 1e-26))
    al = np.full(T.shape, alpha_cm, dtype=np.float32)
    return R, T, ne, nh, al


@pytest.mark.parametrize("alpha", [1e-12, 1e-10, 3e-9, 1e-7])
def test_uniform_slab_absorption(alpha):
    R, T, ne, nh, al = _slab(alpha)
    L = NLOS * DZ_MM * 1e8
    eps = ne[0, 0, 0] * nh[0, 0, 0] * 1e-26
    r = ts.synthesize(R, T, ne, nh=nh, alpha=al, coord=zcoord())
    np.testing.assert_allclose(r.M0, eps / alpha * (1 - np.exp(-alpha * L)), rtol=1e-5)
    np.testing.assert_allclose(r.tau, alpha * L, rtol=1e-5)


@pytest.mark.parametrize("side", [+1, -1])
def test_absorption_depends_on_observer_side(side):
    """Emission only from the top half; an absorber everywhere. From above (side=+1)
    the emitting half is in front; from below the whole slab is in the way."""
    R, T, ne, nh, al = _slab(1e-9)
    T = T.copy()
    T[..., : NLOS // 2] = 1e4  # bottom half cold: no emission
    L2 = NLOS // 2 * DZ_MM * 1e8
    eps = ne[0, 0, 0] * nh[0, 0, 0] * 1e-26
    r = ts.synthesize(R, T, ne, nh=nh, alpha=al, coord=zcoord(), observer_side=side, refine=False)
    top = eps / 1e-9 * (1 - np.exp(-1e-9 * L2))
    expected = top if side == +1 else top * np.exp(-1e-9 * L2)
    np.testing.assert_allclose(r.M0, expected, rtol=1e-5)
