"""Kernel vs. independent reference on random boxes, and memory-layout independence."""

import numpy as np
import pytest
from reference import ref_column

import thinsynthesis as ts

AX = {"x": 0, "y": 1, "z": 2}


def peaked_line():
    lT = np.arange(4.0, 8.0 + 1e-9, 0.05)
    ln = np.arange(7.0, 12.0 + 1e-9, 0.1)
    G = 1e-26 * np.exp(-0.5 * ((lT - 5.9) / 0.15) ** 2)[None, :] * (1 + 0.05 * (ln[:, None] - 9))
    return ts.Response.line(lT, G, ln, m_u=55.845)


def random_box(shape=(5, 4, 30), seed=3):
    rng = np.random.default_rng(seed)
    T = (10 ** (5.5 + 0.8 * rng.random(shape))).astype(np.float32)
    ne = (10 ** (8.5 + rng.random(shape))).astype(np.float32)
    nh = (ne * (0.8 + 0.1 * rng.random(shape))).astype(np.float32)
    v = (20 * rng.standard_normal(shape)).astype(np.float32)
    return T, ne, nh, v


def coord_for(n, seed=4):
    rng = np.random.default_rng(seed)
    z = np.cumsum(0.03 + 0.04 * rng.random(n))  # stretched grid, Mm
    return z, np.abs(np.gradient(z))


@pytest.mark.parametrize("los", ["x", "y", "z"])
@pytest.mark.parametrize("refine", [False, True])
def test_kernel_matches_reference(los, refine):
    R = peaked_line()
    T, ne, nh, v = random_box()
    ax = AX[los]
    z, dl = coord_for(T.shape[ax])
    periodic = ax != 2
    r = ts.synthesize(
        R,
        T,
        ne,
        v,
        nh=nh,
        los=los,
        coord=z,
        dl=dl,
        xi=3.0,
        cube=False,
        refine=refine,
        refine_dlogT=0.05,
        n_sub_max=6,
    )
    Tm, nem, nhm, vm = (np.moveaxis(a, ax, -1).astype(np.float64) for a in (T, ne, nh, v))
    checked = 0
    for i in range(Tm.shape[0]):
        for j in range(Tm.shape[1]):
            M0, M1, M2, _, _ = ref_column(
                R,
                Tm[i, j],
                nem[i, j],
                nhm[i, j],
                vm[i, j],
                z,
                dl,
                periodic=periodic,
                refine=refine,
                dlogT=0.05,
                nsub_max=6,
                xi=3.0,
            )
            np.testing.assert_allclose(r.M0[i, j], M0, rtol=2e-5)
            np.testing.assert_allclose(r.M1[i, j], M1, atol=2e-4)
            np.testing.assert_allclose(r.M2[i, j], M2, rtol=2e-5)
            checked += 1
    assert checked == Tm.shape[0] * Tm.shape[1]


def _layouts(a):
    """Same logical array in several memory layouts (all without changing values)."""
    big = np.zeros((a.shape[0] + 2, a.shape[1] + 3, a.shape[2] * 2), dtype=a.dtype)
    big[1:-1, 2:-1, ::2] = a
    return {
        "C": np.ascontiguousarray(a),
        "F": np.asfortranarray(a),
        "strided": big[1:-1, 2:-1, ::2],
        "transposed": np.ascontiguousarray(np.transpose(a, (2, 0, 1))).transpose(1, 2, 0),
        "f64": np.asfortranarray(a.astype(np.float64)),
    }


@pytest.mark.parametrize("los", ["x", "y", "z"])
def test_results_independent_of_layout(los):
    R = peaked_line()
    T, ne, nh, v = random_box(shape=(6, 5, 7))
    ax = AX[los]
    z, dl = coord_for(T.shape[ax])
    kw = {"los": los, "coord": z, "dl": dl, "refine": True, "refine_dlogT": 0.05, "metrics": True}
    ref = ts.synthesize(R, T, ne, v, nh=nh, **kw)
    LT, LN, LH, LV = (_layouts(a) for a in (T, ne, nh, v))
    for name in LT:
        r = ts.synthesize(R, LT[name], LN[name], LV[name], nh=LH[name], **kw)
        for key in ("M0", "M1", "M2", "z_mean", "z_lo"):
            np.testing.assert_allclose(r[key], ref[key], rtol=1e-6, atol=1e-6, err_msg=f"{name} {key}")
        np.testing.assert_allclose(r.I, ref.I, rtol=1e-6, atol=1e-6 * ref.I.max(), err_msg=name)
        if name == "F":
            assert r.M0.flags.f_contiguous and r.I.flags.f_contiguous
        if name == "C":
            assert r.M0.flags.c_contiguous and r.I.flags.c_contiguous


def test_inputs_are_not_copied_or_modified():
    R = peaked_line()
    T, ne, nh, v = (np.asfortranarray(a) for a in random_box())
    keep = [a.copy() for a in (T, ne, nh, v)]
    for a in (T, ne, nh, v):
        a.setflags(write=False)  # a write would raise
    ts.synthesize(R, T, ne, v, nh=nh, coord=coord_for(T.shape[2])[0])
    for a, b in zip((T, ne, nh, v), keep):
        np.testing.assert_array_equal(a, b)
