"""Flux conservation of the automatic velocity axis, table edges, input validation,
non-finite inputs, cell faces on stretched grids and cube memory options."""

import inspect

import numpy as np
import pytest
from reference import ref_column, ref_faces

import thinsynthesis as ts

Z = np.arange(40) * 0.1


def column_box(T_col, ne_col=1e10, v_col=0.0, n2=(2, 3)):
    shp = (*n2, np.size(T_col))

    def f(x):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(x, dtype=np.float32), shp))

    T, ne, v = f(T_col), f(ne_col), f(v_col)
    return T, ne, (np.float32(0.85) * ne).astype(np.float32), v


def flat_line(lT=(4.0, 6.0), n=41, **kw):
    return ts.Response.line(np.linspace(*lT, n), np.full(n, 1e-24), m_u=16.0, **kw)


# ------------------------------------------------------------- automatic velocity axis
def test_auto_range_includes_clamped_temperatures():
    """T above the table with T_outside='clamp' still emits: it must be inside the axis."""
    R = flat_line((5.0, 6.0), 21, T_outside="clamp")
    T, ne, nh, v = column_box(np.full(40, 10**6.5), v_col=50.0)
    r = ts.synthesize(R, T, ne, v, nh=nh, coord=Z)
    np.testing.assert_allclose(r.I.sum(-1) * 1.0, r.M0, rtol=1e-5)
    assert r.v[0] < 50.0 < r.v[-1]


def test_auto_range_includes_dense_weak_contributions():
    """A response far below its peak can dominate through the density weight."""
    lT = np.linspace(4.0, 6.0, 41)
    R = ts.Response.line(lT, np.where(lT < 4.5, 1e-6, 1.0) * 1e-24, m_u=16.0)
    k = np.arange(40)
    T_col = np.where(k < 10, 10**4.2, 10**5.5)
    ne_col = np.where(k < 10, 1e15, 1e9)
    v_col = np.where(k < 10, -200.0, 0.0)  # the dense cold layer falls fast
    T, ne, nh, v = column_box(T_col, ne_col, v_col)
    r = ts.synthesize(R, T, ne, v, nh=nh, coord=Z, refine=False)
    np.testing.assert_allclose(r.I.sum(-1), r.M0, rtol=1e-5)
    assert r.v[-1] > 200.0  # observer above: u = -200 km/s is a redshift of +200 km/s


# ------------------------------------------------------------- table edges
def test_float32_axis_keeps_last_node():
    ax = np.linspace(5, 7, 1001, dtype=np.float32)
    R = ts.Response.band(ax, np.ones(ax.size))
    assert R._lt[1]  # detected as uniform
    T = 10.0 ** ax.astype(np.float64)
    np.testing.assert_allclose(R(T), 1.0)
    np.testing.assert_allclose(R(np.array([1e7, 1e5])), 1.0)
    assert R(np.array([10**7.01]))[0] == 0.0


def test_uniform_lookup_matches_nonuniform_search():
    rng = np.random.default_rng(1)
    ax = np.linspace(4, 8, 81, dtype=np.float32)
    tab = rng.random(ax.size)
    Ru = ts.Response.band(ax, tab)
    Rn = ts.Response.band(np.concatenate([ax[:40], ax[40:] + 1e-3 * np.arange(41)]), tab)  # non-uniform
    assert Ru._lt[1] and not Rn._lt[1]
    x = rng.uniform(4, 7.99, 2000)
    np.testing.assert_allclose(Ru(10**x), np.interp(x, ax.astype(np.float64), tab), rtol=1e-12, atol=1e-12)


def test_negative_table_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        ts.Response.band(np.linspace(4, 6, 5), -np.ones(5))


# ------------------------------------------------------------- inputs
def test_ne_none_only_for_density_free_responses():
    T, ne, nh, _ = column_box(np.full(40, 1e6))
    R1 = ts.Response.band(np.linspace(5, 7, 21), np.ones(21), weight="none")
    a = ts.synthesize(R1, T, None, coord=Z)
    b = ts.synthesize(R1, T, ne, coord=Z)
    np.testing.assert_array_equal(a.M0, b.M0)
    with pytest.raises(ValueError, match="ne is required"):
        ts.synthesize(ts.Response.band(np.linspace(5, 7, 21), np.ones(21)), T, None, nh=nh, coord=Z)
    R2 = ts.Response.band(np.linspace(5, 7, 21), np.ones((3, 21)), np.array([8.0, 9.0, 10.0]), weight="none")
    with pytest.raises(ValueError, match="ne is required"):
        ts.synthesize(R2, T, None, coord=Z)


@pytest.mark.parametrize(
    "kw",
    [
        {"dv": 0.0},
        {"dv": np.nan},
        {"observer_side": 3},
        {"profile": "gauss"},
        {"n_sub_max": 0},
        {"n_sub_max": 2.5},
        {"refine_dlogT": 0.0},
        {"k_sigma": -1.0},
        {"v_range": (5, -5)},
        {"v_range": (-np.inf, 5)},
        {"quantiles": (0.9, 0.1)},
        {"xi": -1.0},
        {"band_frac": 1.0},
        {"z_band": (2.0, 1.0)},
        {"crop_rel": 2.0},
        {"max_cube_gb": 0.0},
    ],
)
def test_invalid_options_raise(kw):
    T, ne, nh, v = column_box(np.full(40, 1e5))
    with pytest.raises(ValueError):
        ts.synthesize(flat_line(), T, ne, v, nh=nh, coord=Z, **kw)


@pytest.mark.parametrize("field", ["T", "ne", "nh", "v", "alpha"])
def test_non_finite_input_marks_only_its_column(field):
    T, ne, nh, v = column_box(np.full(40, 1e5))
    al = np.full(T.shape, 1e-10, dtype=np.float32)
    arrays = {"T": T, "ne": ne, "nh": nh, "v": v, "alpha": al}
    arrays[field][0, 1, 7] = np.nan
    r = ts.synthesize(
        flat_line(), T, ne, v, nh=nh, alpha=al, coord=Z, metrics=True, v_range=(-60, 60), refine=False
    )
    bad = np.zeros(r.M0.shape, bool)
    bad[0, 1] = True
    for m in (r.M0, r.M1, r.M2, r.tau, r.z_mean):
        assert np.all(np.isnan(m[bad])) and np.all(np.isfinite(m[~bad]))
    assert np.all(np.isnan(r.I[0, 1])) and np.all(np.isfinite(r.I[~bad]))
    assert r.info["n_invalid_columns"] == 1


# ------------------------------------------------------------- spectral profile
def test_default_bin_profile_conserves_flux_for_any_dv():
    T, ne, nh, v = column_box(np.full(40, 1e5))
    for dv in (0.5, 7.0, 100.0):
        r = ts.synthesize(flat_line(), T, ne, v, nh=nh, coord=Z, dv=dv)
        np.testing.assert_allclose(r.I.sum(-1) * dv, r.M0, rtol=1e-5)
    s = ts.synthesize(flat_line(), T, ne, v, nh=nh, coord=Z, dv=100.0, profile="sample")
    assert abs(s.I.sum(-1)[0, 0] * 100.0 / s.M0[0, 0] - 1.0) > 0.5  # documented limitation


def test_I_lambda_jacobian():
    T, ne, nh, v = column_box(np.full(40, 1e5))
    R = flat_line(lambda0=1031.912)
    r = ts.synthesize(R, T, ne, v, nh=nh, coord=Z)
    Il = r.I_lambda()
    dlam = np.diff(r.wavelength).mean()
    np.testing.assert_allclose(Il.sum(-1) * dlam, r.M0, rtol=1e-4)


# ------------------------------------------------------------- cube memory
def test_cube_budget_is_checked_before_allocating():
    T, ne, nh, v = column_box(np.full(40, 1e5))
    with pytest.raises(ValueError, match="max_cube_gb"):
        ts.synthesize(flat_line(), T, ne, v, nh=nh, coord=Z, dv=1e-6, max_cube_gb=1.0)


def test_crop_copy_is_compact():
    T, ne, nh, v = column_box(np.full(40, 1e5))
    r = ts.synthesize(
        flat_line(), T, ne, v, nh=nh, coord=Z, v_range=(-500, 500), crop_rel=1e-6, crop_copy=True
    )
    assert r.I.base is None and r.I.size < 6 * 1001
    assert r.I.flags.c_contiguous


# ------------------------------------------------------------- cell faces
def test_frac_band_with_midpoint_faces_on_stretched_grid():
    zc = np.array([0.0, 1.0, 4.0])
    T = np.full((1, 1, 3), 1e6, dtype=np.float32)
    ne = np.full_like(T, 1e9)
    R = ts.Response.band(np.linspace(5, 7, 21), np.ones(21))
    r = ts.synthesize(R, T, ne, nh=ne, coord=zc, metrics=True, z_band=(0.5, 2.5), refine=False)
    np.testing.assert_allclose(r.frac_band[0, 0], 1.0 / 3.0, rtol=1e-6)
    np.testing.assert_allclose(r.z_mean[0, 0], (0.0 * 1 + 1.5 * 2 + 4.0 * 3) / 6, rtol=1e-6)
    # explicit faces give the same, and M0 = sum of the face widths
    f = ts.synthesize(R, T, ne, nh=ne, coord=zc, faces=[-0.5, 0.5, 2.5, 5.5], metrics=True, z_band=(0.5, 2.5))
    np.testing.assert_allclose(f.frac_band, r.frac_band, rtol=1e-6)
    np.testing.assert_allclose(f.M0, r.M0, rtol=1e-6)


def test_faces_validation():
    T = np.full((1, 1, 3), 1e6, dtype=np.float32)
    R = ts.Response.band(np.linspace(5, 7, 21), np.ones(21), weight="none")
    with pytest.raises(ValueError):
        ts.synthesize(R, T, None, coord=[0.0, 1.0, 4.0], faces=[0.0, 2.0, 1.0, 5.0])
    with pytest.raises(ValueError):
        ts.synthesize(R, T, None, coord=[0.0, 1.0, 4.0], faces=[0.5, 0.6, 2.5, 5.5])  # centre 0 outside
    with pytest.raises(ValueError):
        ts.synthesize(R, T, None, coord=[0.0, 1.0, 4.0], faces=[-0.5, 0.5, 2.5, 5.5], dl=[1, 1, 1])


@pytest.mark.parametrize("decreasing", [False, True])
def test_kernel_matches_reference_with_default_faces(decreasing):
    rng = np.random.default_rng(7)
    n = 50
    z = np.cumsum(0.02 + 0.2 * rng.random(n) ** 3)  # strongly stretched
    lT_col = 4.2 + 2.0 / (1 + np.exp(-(z - z.mean()) / 0.15))  # sharp transition region
    T_col = 10**lT_col
    ne_col = 1e10 * (T_col / 1e6) ** -1
    v_col = 10 * np.sin(z)
    if decreasing:
        z = -z  # same fields, coordinate decreasing with the index
    T, ne, nh, v = column_box(T_col, ne_col, v_col, n2=(1, 1))
    lT = np.linspace(4.0, 7.0, 61)
    R = ts.Response.line(lT, 1e-24 * np.exp(-0.5 * ((lT - 5.3) / 0.2) ** 2), m_u=16.0)
    r = ts.synthesize(R, T, ne, v, nh=nh, coord=z, cube=False, metrics=True, refine_dlogT=0.05, n_sub_max=6)
    M0, M1, M2, S, _ = ref_column(
        R,
        T_col,
        ne_col,
        0.85 * ne_col,
        v_col,
        z,
        None,
        periodic=False,
        refine=True,
        dlogT=0.05,
        nsub_max=6,
        faces=ref_faces(z),
    )
    np.testing.assert_allclose(r.M0[0, 0], M0, rtol=2e-5)
    np.testing.assert_allclose(r.M1[0, 0], M1, atol=2e-4)
    np.testing.assert_allclose(r.M2[0, 0], M2, rtol=2e-5)
    np.testing.assert_allclose(r.z_mean[0, 0], (S[:, 0] * S[:, 3]).sum() / M0, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------- loaders
def test_chianti_loader_requires_explicit_abundance():
    p = inspect.signature(ts.Response.from_chianti_sav).parameters["abund_dex"]
    assert p.default is inspect.Parameter.empty and p.kind is inspect.Parameter.KEYWORD_ONLY


def test_bifrost_proto_loader_reads_the_weight():
    pytest.importorskip("bifrost_proto")
    R = ts.Response.from_bifrost_proto("aia171")
    assert R.weight == "ne_nh" and R.kind == "band" and R.ne_outside == "zero"
    assert "DN" in R.units


@pytest.mark.parametrize("ratio", [0.05, 0.2, 0.25, 0.3, 0.6, 2.0])
def test_bin_profile_matches_exact_bin_integrals(ratio):
    """Both branches (corrected sampling for dv <= sigma/4, erf otherwise) vs scipy erf."""
    special = pytest.importorskip("scipy.special")
    T, ne, nh, v = column_box(np.full(40, 1e5), v_col=3.3, n2=(1, 1))
    R = flat_line()
    sigma = float(np.sqrt(1.380649e-16 * 1e5 / (16.0 * 1.66053906660e-24)) / 1e5)
    dv = ratio * sigma
    r = ts.synthesize(
        R, T, ne, v, nh=nh, coord=Z, refine=False, dv=dv, v_range=(-15 * sigma, 15 * sigma), k_sigma=8.0
    )  # k_sigma=8 so that the truncation (exp(-k^2/2)) is below the tolerance
    vv = r.v.astype(np.float64)
    mu = -3.3
    edges = (np.concatenate([vv - dv / 2, [vv[-1] + dv / 2]]) - mu) / (np.sqrt(2) * sigma)
    exact = r.M0[0, 0] * 0.5 * np.diff(special.erf(edges)) / dv
    np.testing.assert_allclose(r.I[0, 0], exact, rtol=0, atol=2e-6 * exact.max())


# ------------------------------------------------------------- review of 0.2.0
SIGMA_1MK = float(np.sqrt(1.380649e-16 * 1e6 / (16.0 * 1.66053906660e-24)) / 1e5)  # O at 1 MK


def _exact_bins(r, mu, sigma, dv):
    special = pytest.importorskip("scipy.special")
    vv = r.v.astype(np.float64)
    a = (vv - dv / 2 - mu) / (np.sqrt(2) * sigma)
    b = (vv + dv / 2 - mu) / (np.sqrt(2) * sigma)
    return 0.5 * (special.erf(b) - special.erf(a)) / dv


@pytest.mark.parametrize("v_range", [(0.0, 100.0), (-100.0, 0.0), (-37.0, 12.0), (30.0, 140.0)])
@pytest.mark.parametrize("dv", [1.0, 5.0, 20.0])
def test_bin_profile_is_exact_at_window_edges(v_range, dv):
    """Windows that cut the profile (through the peak or in a wing): edge bins as accurate
    as interior ones, for both branches (dv/sigma = 0.04, 0.22 sampled; 0.88 erf)."""
    T, ne, nh, v = column_box(np.full(40, 1e6), n2=(1, 1))
    R = flat_line((5.0, 7.0))
    r = ts.synthesize(R, T, ne, v, nh=nh, coord=Z, refine=False, dv=dv, v_range=v_range, k_sigma=8.0)
    exact = r.M0[0, 0] * _exact_bins(r, 0.0, SIGMA_1MK, dv)
    peak = r.M0[0, 0] / (np.sqrt(2 * np.pi) * SIGMA_1MK)
    np.testing.assert_allclose(r.I[0, 0], exact, rtol=0, atol=2e-6 * peak)
    np.testing.assert_allclose(r.I[0, 0, 0], exact[0], rtol=1e-4)


def test_bin_profile_is_never_negative():
    T, ne, nh, v = column_box(np.full(40, 1e6), n2=(1, 1))
    for dv in (1.0, 5.0, 20.0):
        r = ts.synthesize(flat_line((5.0, 7.0)), T, ne, v, nh=nh, coord=Z, dv=dv, v_range=(-400, 400))
        assert r.I.min() >= 0.0
        np.testing.assert_allclose(r.I.sum() * dv, r.M0.sum(), rtol=1e-5)  # range retains the flux


@pytest.mark.parametrize("refine", [False, True])
def test_periodic_synthesis_is_invariant_under_rotation(refine):
    """Explicit, asymmetric faces: rotating the periodic column (and its faces by one
    period) must not change anything."""
    lTax = np.linspace(4, 8, 401)
    R = ts.Response.band(lTax, np.maximum(0, 1 - np.abs(lTax - 6)), weight="none")
    centres = np.array([0.2, 1.3, 3.8])
    faces = np.array([0.0, 1.0, 3.0, 4.0])
    lT = np.array([5.0, 6.0, 7.0])
    out = []
    for shift in range(3):
        c = np.concatenate([centres[shift:], centres[:shift] + 4.0])
        f = np.concatenate([faces[shift:-1], faces[: shift + 1] + 4.0])
        T = (10.0 ** np.roll(lT, -shift)).reshape(1, 1, 3).astype(np.float32)
        r = ts.synthesize(R, T, None, los=2, coord=c, faces=f, periodic=True, length_unit="cm", refine=refine)
        out.append(r.M0[0, 0])
    np.testing.assert_allclose(out, out[0], rtol=1e-6)


@pytest.mark.parametrize("n_bad", [1, 2])
def test_crop_ignores_invalid_columns(n_bad):
    T, ne, nh, v = column_box(np.full(40, 1e6), n2=(1, 2))
    ref = ts.synthesize(flat_line((5.0, 7.0)), T, ne, v, nh=nh, coord=Z, v_range=(-500, 500), crop_rel=1e-6)
    ne = ne.copy()
    ne[0, :n_bad, 3] = np.nan
    r = ts.synthesize(
        flat_line((5.0, 7.0)), T, ne, v, nh=nh, coord=Z, v_range=(-500, 500), crop_rel=1e-6, crop_copy=True
    )
    if n_bad == 1:
        assert r.I.shape == ref.I.shape and np.array_equal(r.v, ref.v)
        assert np.all(np.isnan(r.I[0, 0])) and np.array_equal(r.I[0, 1], ref.I[0, 1])
    else:  # every column invalid: nothing to crop on, the cube stays whole and NaN
        assert r.I.shape[-1] == 1001 and np.all(np.isnan(r.I))
    assert r.info["n_invalid_columns"] == n_bad


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("T", np.nan), ("T", np.inf), ("T", -np.inf), ("T", 0.0), ("T", -1e6),
        ("ne", np.nan), ("ne", np.inf), ("ne", -np.inf), ("ne", -1.0),
        ("nh", np.nan), ("nh", -1.0),
        ("v", np.inf), ("v", -np.inf),
        ("alpha", np.nan), ("alpha", np.inf), ("alpha", -1.0),
    ],
)  # fmt: skip
def test_unphysical_values_invalidate_the_column(field, value, refine):
    T, ne, nh, v = column_box(np.full(40, 1e6), n2=(1, 2))
    al = np.full(T.shape, 1e-10, dtype=np.float32)
    arrays = {"T": T, "ne": ne, "nh": nh, "v": v, "alpha": al}
    arrays[field][0, 1, 7] = value
    R = flat_line((5.0, 7.0), T_outside="clamp")
    r = ts.synthesize(R, T, ne, v, nh=nh, alpha=al, coord=Z, v_range=(-200, 200), refine=refine)
    assert np.isnan(r.M0[0, 1]) and np.isnan(r.tau[0, 1]) and np.all(np.isnan(r.I[0, 1]))
    assert np.isfinite(r.M0[0, 0]) and np.isfinite(r.tau[0, 0])
    assert r.info["n_invalid_columns"] == 1


def test_negative_alpha_no_longer_amplifies():
    R = ts.Response.band(np.linspace(5, 7, 21), np.ones(21), weight="none")
    T = np.full((1, 1, 2), 1e6, dtype=np.float32)
    r = ts.synthesize(
        R, T, None, coord=[0.5, 1.5], length_unit="cm", alpha=np.full_like(T, -1.0), refine=False
    )
    assert np.isnan(r.M0[0, 0]) and np.isnan(r.tau[0, 0])
