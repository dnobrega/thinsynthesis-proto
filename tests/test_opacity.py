"""EUV continuum absorption by H I, He I and He II (Verner et al. 1996) and conservative
sub-cell reconstruction of absorbers and densities."""

import math

import numpy as np
import pytest

import thinsynthesis as ts
from thinsynthesis.opacity import HC_EV_A, VERNER96, edge_wavelength_A, sigma_bf_cm2

# Values in cm^2 per absorber from the absorption guide (computed with the same fit)
GUIDE = {
    94: (8.205389e-21, 1.851017e-19, 1.341856e-19),
    131: (2.298462e-20, 4.548637e-19, 3.458570e-19),
    171: (5.189654e-20, 8.837975e-19, 7.268415e-19),
    174: (5.470740e-20, 9.210779e-19, 7.625096e-19),
    193: (7.483116e-20, 1.171886e-18, 1.012926e-18),
    195.119: (7.733371e-20, 1.201358e-18, 1.043536e-18),
    211: (9.783133e-20, 1.431156e-18, 1.290603e-18),
    284.16: (2.368745e-19, 2.665124e-18, 0.0),
    303.78: (2.881784e-19, 3.038217e-18, 0.0),
    335: (3.834715e-19, 3.663155e-18, 0.0),
    1031.912: (0.0, 0.0, 0.0),
}
EDGE_SIGMA = {"HI": 6.34630e-18, "HeI": 7.43470e-18, "HeII": 1.58728e-18}
SPECIES = ("HI", "HeI", "HeII")


# ------------------------------------------------------------- atomic data
@pytest.mark.parametrize("lam", list(GUIDE))
def test_cross_sections_match_the_table(lam):
    for sp, ref in zip(SPECIES, GUIDE[lam]):
        got = sigma_bf_cm2(lam, sp)
        if ref == 0.0:
            assert got == 0.0
        else:
            np.testing.assert_allclose(got, ref, rtol=1e-6)


@pytest.mark.parametrize("sp", SPECIES)
def test_edges_from_both_sides(sp):
    lam = edge_wavelength_A(sp)
    np.testing.assert_allclose(lam, HC_EV_A / VERNER96[sp][0], rtol=1e-15)
    np.testing.assert_allclose(sigma_bf_cm2(lam * (1 - 1e-9), sp), EDGE_SIGMA[sp], rtol=2e-5)
    assert sigma_bf_cm2(lam * (1 + 1e-9), sp) == 0.0


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan, np.inf, 0.2])  # 0.2 A = 62 keV > 50 keV
def test_cross_section_rejects_bad_wavelengths(bad):
    with pytest.raises(ValueError):
        sigma_bf_cm2(bad, "HI")
    with pytest.raises(ValueError):
        sigma_bf_cm2(171.0, "HeIII")


def test_errata_pair_at_303():
    """A He I screen of 1e18 cm^-2 at 303.78 A has tau = 3.038217; the same column of
    He II has tau = 0 (its edge is at 227.8 A). This pair catches a He I / He II mix-up."""
    assert 1e18 * sigma_bf_cm2(303.78, "HeI") == pytest.approx(3.038217, rel=1e-6)
    assert 1e18 * sigma_bf_cm2(303.78, "HeII") == 0.0


# ------------------------------------------------------------- Opacity object
def test_bf_h_he_requires_every_active_species():
    n = np.ones((1, 1, 3))
    with pytest.raises(ValueError, match="n_HeII"):
        ts.Opacity.bf_h_he(193.0, n_HI=n, n_HeI=n)
    o = ts.Opacity.bf_h_he(193.0, n_HI=n, omit=("HeI", "HeII"))
    assert o.species == ("HI",) and o.omitted == ("HeI", "HeII")
    with pytest.raises(ValueError, match="both given"):
        ts.Opacity.bf_h_he(193.0, n_HI=n, n_HeI=n, n_HeII=n, omit=("HeII",))
    with pytest.raises(ValueError, match="unknown"):
        ts.Opacity.bf_h_he(193.0, n_HI=n, omit=("He",))
    # He II has sigma = 0 at 303.78 A: its population is not needed and is ignored if given
    o = ts.Opacity.bf_h_he(303.78, n_HI=n, n_HeI=n)
    assert o.species == ("HI", "HeI")
    assert ts.Opacity.bf_h_he(303.78, n_HI=n, n_HeI=n, n_HeII=n).species == ("HI", "HeI")
    # 1031.9 A: no absorber at all
    assert ts.Opacity.bf_h_he(1031.912).species == ()


def test_info_records_the_model_as_scalars(tmp_path):
    h5py = pytest.importorskip("h5py")
    T, nHI, nHeI, nHeII = slab(n_cells=4)
    o = ts.Opacity.bf_h_he(195.119, n_HI=nHI, n_HeI=nHeI, n_HeII=nHeII)
    r = ts.synthesize(flat_band(), T, None, coord=z_cells(4), length_unit="cm", opacity=o)
    info = r.info
    assert info["opacity_model"] == "bf_h_he_verner96" and info["opacity_wavelength_A"] == 195.119
    for sp, ref in zip(SPECIES, GUIDE[195.119]):
        assert info[f"opacity_sigma_{sp}_cm2"] == pytest.approx(ref, rel=1e-6)
    from thinsynthesis.io import save_hdf5

    save_hdf5(tmp_path / "r.h5", r)
    with h5py.File(tmp_path / "r.h5") as f:
        assert f.attrs["opacity_sigma_HeI_cm2"] == pytest.approx(GUIDE[195.119][1], rel=1e-6)


# ------------------------------------------------------------- helpers
def flat_band(lT=(4.0, 8.0)):
    """Band response, R = 1 everywhere, weight 'none': the emissivity is 1 per cm."""
    return ts.Response.band(np.linspace(*lT, 41), np.ones(41), weight="none")


def z_cells(n, length=1e8):
    return (np.arange(n) + 0.5) * length / n


def slab(n_cells=100, n=(1e10, 1e9, 1e8), T=1e6, shape=(1, 1)):
    full = (*shape, n_cells)
    return (np.full(full, T, np.float32), *(np.full(full, x, np.float32) for x in n))


def opac(lam, nHI, nHeI, nHeII):
    return ts.Opacity.bf_h_he(lam, n_HI=nHI, n_HeI=nHeI, n_HeII=nHeII)


# ------------------------------------------------------------- slab at 193 A
@pytest.mark.parametrize("side", [+1, -1])
def test_uniform_slab_at_193(side):
    """(n_HI, n_HeI, n_HeII) = (1e10, 1e9, 1e8) cm^-3, 1 Mm: tau = 0.20214904, background
    transmission 0.81697316, emission / thin emission = 0.90540545."""
    T, nHI, nHeI, nHeII = slab()
    r = ts.synthesize(
        flat_band(), T, None, coord=z_cells(100), length_unit="cm", opacity=opac(193.0, nHI, nHeI, nHeII),
        observer_side=side,
    )  # fmt: skip
    tau = r.tau[0, 0]
    assert tau == pytest.approx(0.20214904, rel=2e-6)
    assert math.exp(-tau) == pytest.approx(0.81697316, rel=2e-6)
    assert r.M0[0, 0] / 1e8 == pytest.approx(0.90540545, rel=2e-6)
    # same as the grey alpha= path with alpha = sum n_i sigma_i
    al = sum(n * sigma_bf_cm2(193.0, sp) for n, sp in zip((nHI, nHeI, nHeII), SPECIES))
    g = ts.synthesize(
        flat_band(), T, None, coord=z_cells(100), length_unit="cm", alpha=al, observer_side=side
    )
    np.testing.assert_allclose(g.M0, r.M0, rtol=2e-6)
    np.testing.assert_allclose(g.tau, r.tau, rtol=2e-6)


@pytest.mark.parametrize("scale", [1e-12, 1e3])
def test_optically_thin_and_thick_limits(scale):
    """Uniform slab: M0 = eps (1 - exp(-tau)) / alpha, i.e. eps L for tau -> 0 and the
    source-function limit eps / alpha for tau >> 1."""
    T, nHI, _, _ = slab()
    nHI = nHI * np.float32(scale)
    o = ts.Opacity.bf_h_he(193.0, n_HI=nHI, omit=("HeI", "HeII"))
    r = ts.synthesize(flat_band(), T, None, coord=z_cells(100), length_unit="cm", opacity=o)
    alpha = float(nHI[0, 0, 0]) * sigma_bf_cm2(193.0, "HI")
    tau = alpha * 1e8
    np.testing.assert_allclose(r.tau[0, 0], tau, rtol=2e-6)
    np.testing.assert_allclose(r.M0[0, 0], -math.expm1(-tau) / alpha, rtol=2e-6)


def test_screen_in_front_or_behind_an_emitting_layer():
    """Cold absorbing screen (R = 0 there) next to a hot emitting layer: it only dims the
    emission when it lies between the layer and the observer."""
    n = 40
    T = np.where(np.arange(n) < n // 2, 1e4, 1e6).reshape(1, 1, n).astype(np.float32)  # cold at low z
    R = ts.Response.band(np.linspace(5.5, 7.0, 31), np.ones(31), weight="none")  # T = 1e4 K: R = 0
    nHI = np.where(T < 1e5, 1e11, 0.0).astype(np.float32)
    o = ts.Opacity.bf_h_he(171.0, n_HI=nHI, omit=("HeI", "HeII"))
    z = z_cells(n)
    tau_screen = 1e11 * sigma_bf_cm2(171.0, "HI") * 0.5e8
    kw = {"coord": z, "length_unit": "cm", "opacity": o, "refine": False}
    above = ts.synthesize(R, T, None, observer_side=+1, **kw)  # screen behind the layer
    below = ts.synthesize(R, T, None, observer_side=-1, **kw)  # screen in front
    np.testing.assert_allclose(above.M0[0, 0], 0.5e8, rtol=2e-6)
    np.testing.assert_allclose(below.M0[0, 0], 0.5e8 * math.exp(-tau_screen), rtol=2e-6)
    np.testing.assert_allclose(above.tau, below.tau, rtol=1e-6)


# ------------------------------------------------------------- conservation and geometry
def jumpy_column(n=60, seed=3):
    """A transition region: T and the populations jump by orders of magnitude."""
    rng = np.random.default_rng(seed)
    z = np.cumsum(0.02 + 0.2 * rng.random(n) ** 3)  # stretched, Mm
    lT = 4.0 + 2.2 / (1 + np.exp(-(z - z.mean()) / 0.1))
    T = 10**lT
    nHI = 1e11 * (T / 1e4) ** -3.0
    nHeI = 1e10 * (T / 1e4) ** -2.5
    nHeII = 1e9 * np.exp(-(((lT - 4.9) / 0.3) ** 2))
    return z, T, nHI, nHeI, nHeII


def as_box(*cols, shape=(1, 1)):
    return [np.broadcast_to(np.asarray(c, np.float32), (*shape, np.size(c))).copy() for c in cols]


def line_response():
    lT = np.linspace(4.0, 7.0, 61)
    return ts.Response.band(lT, 1e-24 * np.exp(-0.5 * ((lT - 5.3) / 0.2) ** 2))


@pytest.mark.parametrize("decreasing", [False, True])
def test_tau_is_the_exact_column_and_ignores_refinement(decreasing):
    z, T, nHI, nHeI, nHeII = jumpy_column()
    if decreasing:
        z = -z
    Tb, a, b, c = as_box(T, nHI, nHeI, nHeII)
    ne = (1.2 * Tb**0 * 1e10).astype(np.float32)
    faces_mid = np.concatenate(
        ([2 * z[0] - 0.5 * (z[0] + z[1])], 0.5 * (z[1:] + z[:-1]), [2 * z[-1] - 0.5 * (z[-1] + z[-2])])
    )
    dl_cm = np.abs(np.diff(faces_mid)) * 1e8
    sig = [sigma_bf_cm2(193.0, sp) for sp in SPECIES]
    exact = float(np.sum((sig[0] * a + sig[1] * b + sig[2] * c)[0, 0].astype(np.float64) * dl_cm))
    taus, m0 = [], []
    for kw in (
        {"refine": False},
        {"n_sub_max": 2},
        {"n_sub_max": 8},
        {"n_sub_max": 32, "refine_dlogT": 0.01},
    ):
        r = ts.synthesize(line_response(), Tb, ne, nh=ne, coord=z, opacity=opac(193.0, a, b, c), **kw)
        taus.append(r.tau[0, 0])
        m0.append(r.M0[0, 0])
    np.testing.assert_allclose(taus, exact, rtol=1e-5)
    # the emission does depend on the refinement (that is its purpose), but converges
    assert abs(m0[3] / m0[2] - 1) < abs(m0[2] / m0[0] - 1) + 1e-6


def test_alpha_path_is_conservative_too():
    z, T, nHI, _, _ = jumpy_column()
    Tb, al = as_box(T, nHI * 1e-17)
    ne = np.full_like(Tb, 1e10)
    t = [
        ts.synthesize(line_response(), Tb, ne, nh=ne, coord=z, alpha=al, n_sub_max=m).tau[0, 0]
        for m in (1, 4, 16)
    ]
    np.testing.assert_allclose(t, t[0], rtol=1e-5)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("los", ["x", "y", "z"])
def test_layout_and_axis_independence(los, order):
    z, T, nHI, nHeI, nHeII = jumpy_column(n=30)
    ref = None
    ax = {"x": 0, "y": 1, "z": 2}[los]
    cols = as_box(T, nHI, nHeI, nHeII, shape=(3, 4))
    cols = [np.require(np.moveaxis(c, -1, ax), requirements=order) for c in cols]
    Tb, a, b, c = cols
    ne = np.require(np.full(Tb.shape, 1e10, np.float32), requirements=order)
    r = ts.synthesize(
        line_response(), Tb, ne, nh=ne, coord=z, los=los, periodic=False, opacity=opac(171.0, a, b, c)
    )
    ref = ts.synthesize(
        line_response(), *as_box(T, shape=(1, 1)), np.full((1, 1, 30), 1e10, np.float32),
        nh=np.full((1, 1, 30), 1e10, np.float32), coord=z, periodic=False,
        opacity=opac(171.0, *as_box(nHI, nHeI, nHeII)),
    )  # fmt: skip
    np.testing.assert_allclose(r.M0, ref.M0[0, 0], rtol=2e-6)
    np.testing.assert_allclose(r.tau, ref.tau[0, 0], rtol=2e-6)


def test_zero_cross_sections_recover_the_thin_synthesis():
    z, T, nHI, nHeI, nHeII = jumpy_column()
    Tb, a, b, c = as_box(T, nHI, nHeI, nHeII)
    ne = np.full_like(Tb, 1e10)
    thin = ts.synthesize(line_response(), Tb, ne, nh=ne, coord=z)
    r = ts.synthesize(line_response(), Tb, ne, nh=ne, coord=z, opacity=opac(1031.912, a, b, c))
    np.testing.assert_array_equal(r.M0, thin.M0)
    assert r.tau[0, 0] == 0.0 and r.info["opacity_species"] == ""


def test_line_cube_reproduces_attenuated_M0():
    z, T, nHI, nHeI, nHeII = jumpy_column()
    Tb, a, b, c = as_box(T, nHI, nHeI, nHeII)
    ne = np.full_like(Tb, 1e10)
    v = np.full_like(Tb, 7.0)
    lT = np.linspace(4.0, 7.0, 61)
    R = ts.Response.line(lT, 1e-24 * np.exp(-0.5 * ((lT - 5.3) / 0.2) ** 2), m_u=55.845)
    thin = ts.synthesize(R, Tb, ne, v, nh=ne, coord=z, dv=0.5)
    r = ts.synthesize(R, Tb, ne, v, nh=ne, coord=z, dv=0.5, opacity=opac(195.119, a, b, c))
    assert r.M0[0, 0] < thin.M0[0, 0]
    np.testing.assert_allclose(r.I.sum(-1) * 0.5, r.M0, rtol=1e-5)


@pytest.mark.parametrize("sp", SPECIES)
def test_each_population_is_validated_on_its_own(sp):
    """A negative population is not hidden by the others being positive."""
    z, T, nHI, nHeI, nHeII = jumpy_column()
    Tb, a, b, c = as_box(T, nHI, nHeI, nHeII, shape=(1, 2))
    pops = dict(zip(SPECIES, (a, b, c)))
    pops[sp][0, 1, 10] = -pops[sp][0, 1, 10] - 1.0
    ne = np.full_like(Tb, 1e10)
    r = ts.synthesize(line_response(), Tb, ne, nh=ne, coord=z, opacity=opac(171.0, *pops.values()))
    assert np.isnan(r.M0[0, 1]) and np.isnan(r.tau[0, 1]) and np.isfinite(r.tau[0, 0])


def test_opacity_and_alpha_are_exclusive():
    T, nHI, nHeI, nHeII = slab(n_cells=4)
    with pytest.raises(ValueError, match="either alpha or opacity"):
        ts.synthesize(
            flat_band(), T, None, coord=z_cells(4), alpha=nHI, opacity=opac(193.0, nHI, nHeI, nHeII)
        )


# ------------------------------------------------------------- conservative densities
def test_conserve_density_keeps_each_cell_content():
    """Weight 'ne' with R = 1: M0 = sum n_e,k dl_k exactly when the densities are
    conserved, whatever the refinement; plain log-linear sub-cells change it."""
    z, T, _, _, _ = jumpy_column()
    ne_col = 1e9 * (T / 1e6) ** -1.0
    Tb, ne = as_box(T, ne_col)
    R = ts.Response.band(np.linspace(3.5, 7.5, 81), np.ones(81), weight="ne")
    exact = ts.synthesize(R, Tb, ne, coord=z, refine=False).M0[0, 0]
    cons = ts.synthesize(R, Tb, ne, coord=z, refine_dlogT=0.01, n_sub_max=16, conserve_density=True)
    plain = ts.synthesize(R, Tb, ne, coord=z, refine_dlogT=0.01, n_sub_max=16)
    np.testing.assert_allclose(cons.M0[0, 0], exact, rtol=1e-5)
    assert abs(plain.M0[0, 0] / exact - 1) > 1e-3
    assert cons.info["conserve_density"] and not plain.info["conserve_density"]


# ------------------------------------------------------------- independent reference
@pytest.mark.parametrize("side", [+1, -1])
@pytest.mark.parametrize("decreasing", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("conserve", [False, True])
def test_kernel_matches_reference_with_absorption(side, decreasing, periodic, conserve):
    """Absorption, refinement, conservative absorbers (and optionally densities) against
    the slow pure-Python reference, on a stretched transition region."""
    from reference import ref_column, ref_faces

    z, T, nHI, nHeI, nHeII = jumpy_column(n=50, seed=11)
    nHI = nHI * 3e-3  # tau ~ a few at 171 A
    ne_col = 1e10 * (T / 1e6) ** -1.0
    v_col = 10 * np.sin(3 * z)
    if decreasing:
        z = -z
    Tb, neb, vb, a, b, c = as_box(T, ne_col, v_col, nHI, nHeI, nHeII)
    lT = np.linspace(4.0, 7.0, 61)
    R = ts.Response.line(lT, 1e-24 * np.exp(-0.5 * ((lT - 5.3) / 0.2) ** 2), m_u=16.0)
    kw = {"refine_dlogT": 0.05, "n_sub_max": 6}
    r = ts.synthesize(
        R, Tb, neb, vb, nh=neb, coord=z, cube=False, observer_side=side, periodic=periodic,
        opacity=opac(171.0, a, b, c), conserve_density=conserve, **kw,
    )  # fmt: skip

    def f64(x):
        return x[0, 0].astype(np.float64)

    sig = [sigma_bf_cm2(171.0, sp) for sp in SPECIES]
    M0, M1, M2, _, tau = ref_column(
        R, f64(Tb), f64(neb), f64(neb), f64(vb), z, None, periodic=periodic, refine=True, dlogT=0.05,
        nsub_max=6, side=side, faces=ref_faces(z), absorbers=list(zip(map(f64, (a, b, c)), sig)),
        conserve_density=conserve,
    )  # fmt: skip
    assert 0.5 < tau < 50
    np.testing.assert_allclose(r.tau[0, 0], tau, rtol=2e-5)
    np.testing.assert_allclose(r.M0[0, 0], M0, rtol=5e-5)
    np.testing.assert_allclose(r.M1[0, 0], M1, atol=5e-4)
    np.testing.assert_allclose(r.M2[0, 0], M2, rtol=5e-5)


# ------------------------------------------------------------- review of 0.4.0
def test_none_population_never_reaches_the_kernel():
    with pytest.raises(ValueError, match="None"):
        ts.Opacity.grey(None)
    with pytest.raises(ValueError, match="None"):
        ts.Opacity(populations=(None,), sigma_cm2=(1.0,), species=("HI",), model="x")
    with pytest.raises(ValueError, match="give n_HI"):
        ts.Opacity.bf_h_he(193.0, n_HI=None, omit=("HeI", "HeII"))  # None means not given


def isolated_cell(nsub, T=(1e5, 1e6, 5e5)):
    """Three cells, absorber [0, n, 0] with tau = 3 at 193 A, emission in all three."""
    R = ts.Response.band(np.linspace(4, 7.5, 71), np.ones(71), weight="none")
    Tb = np.array(T, np.float32).reshape(1, 1, 3)
    n = 3 / (sigma_bf_cm2(193.0, "HI") * 1e8)
    pop = np.array([0, n, 0], np.float32).reshape(1, 1, 3)
    o = ts.Opacity.bf_h_he(193.0, n_HI=pop, omit=("HeI", "HeII"))
    z = np.array([0.5, 1.5, 2.5])
    r = ts.synthesize(R, Tb, None, coord=z, opacity=o, n_sub_max=nsub, refine_dlogT=1e-3, metrics=False)
    thin = ts.synthesize(R, Tb, None, coord=z, refine=False)
    return r.tau[0, 0], r.M0[0, 0] / thin.M0[0, 0]


def test_absorber_next_to_empty_cells_has_no_spike():
    """Reviews of 0.4.0 and 0.4.1: next to an empty cell the rescaled log-linear profile put
    the whole column in one or two sub-cells (7n), and the rescaled linear one still
    exceeded the neighbours (1.32n). The slope-limited profile is flat at an extremum, so
    M0 no longer depends on the refinement at all."""
    from thinsynthesis._kernels import _cons_profile

    for nk in (2, 3, 7, 8, 64):
        o = (np.arange(nk) + 0.5) / nk - 0.5
        out = np.empty(nk)
        _cons_profile(0.0, 1.0, 0.0, True, True, 1.0, 1.0, 0.5, o, nk, out)
        np.testing.assert_array_equal(out, 1.0)
    res = [isolated_cell(m) for m in (7, 8, 16, 64)]
    np.testing.assert_allclose([t for t, _ in res], 3.0, rtol=1e-6)
    np.testing.assert_allclose([q for _, q in res], res[0][1], rtol=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_profile_is_conservative_monotone_and_bounded(seed):
    """Random cells on a stretched grid: the mean is the cell value, the profile is linear
    and monotone, and every value (also the faces) lies between the neighbouring cells."""
    from thinsynthesis._kernels import _cons_profile

    rng = np.random.default_rng(seed)
    xm, xk, xp = 10 ** rng.uniform(-3, 3, 3) * (rng.random(3) > 0.2)
    dist_m, dist_p = rng.uniform(0.1, 3.0, 2)
    h = 0.25 * (dist_m + dist_p)  # faces at the midpoints
    nk = int(rng.integers(2, 40))
    o = 2 * h * ((np.arange(nk) + 0.5) / nk - 0.5)
    out = np.empty(nk)
    _cons_profile(xm, xk, xp, True, True, dist_m, dist_p, h, o, nk, out)
    np.testing.assert_allclose(out.mean(), xk, rtol=1e-12, atol=1e-300)
    lo, hi = min(xm, xk, xp), max(xm, xk, xp)
    faces = xk + (out[-1] - out[0]) / (o[-1] - o[0]) * np.array([-h, h])
    for v in (*out, *faces):
        assert lo * (1 - 1e-12) <= v <= hi * (1 + 1e-12)
    assert np.all(np.diff(out) >= 0) or np.all(np.diff(out) <= 0)


def test_zero_cell_stays_empty():
    """An empty cell keeps zero absorber in every sub-cell, whatever its neighbours."""
    from thinsynthesis._kernels import _cons_profile

    out = np.empty(4)
    _cons_profile(5.0, 0.0, 7.0, True, True, 1.0, 1.0, 0.5, np.linspace(-0.375, 0.375, 4), 4, out)
    assert np.all(out == 0.0)


def test_alpha_and_populations_agree_closely():
    """With a uniform total alpha made of different species in neighbouring cells, the two
    paths differed by the sub-cell placement of each species (9.9 % in 0.4.0, 2.2 % in
    0.4.1). Each species is at an extremum, so the limited profile is flat and both agree."""
    R = ts.Response.band(np.linspace(4, 7.5, 71), np.ones(71), weight="none")
    T = np.array([1e5, 1e6, 5e5], np.float32).reshape(1, 1, 3)
    z = np.array([0.5, 1.5, 2.5])
    sH, sHe = sigma_bf_cm2(193.0, "HI"), sigma_bf_cm2(193.0, "HeI")
    pH = np.array([1e-8 / sH, 0, 1e-8 / sH], np.float32).reshape(1, 1, 3)
    pHe = np.array([0, 1e-8 / sHe, 0], np.float32).reshape(1, 1, 3)
    o = ts.Opacity.bf_h_he(193.0, n_HI=pH, n_HeI=pHe, omit=("HeII",))
    al = (sH * pH + sHe * pHe).astype(np.float32)
    kw = {"coord": z, "n_sub_max": 8, "refine_dlogT": 1e-3}
    a = ts.synthesize(R, T, None, opacity=o, **kw)
    b = ts.synthesize(R, T, None, alpha=al, **kw)
    np.testing.assert_allclose(a.tau, b.tau, rtol=1e-6)
    np.testing.assert_allclose(a.M0, b.M0, rtol=1e-6)
