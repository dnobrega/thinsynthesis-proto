# thinsynthesis-proto

**Optically thin synthesis from 3D simulations with any response function R(T, nₑ).**

`thinsynthesis` integrates

    I = ∫ W(nₑ, n_H) · R(nₑ, T) · φ(v) dl

along a Cartesian line of sight. R is a table that you supply. It can be a CHIANTI contribution function of a spectral line, the temperature response of an imager channel, or a made-up response used to test an instrument design. The package does not depend on any simulation code: you pass the 3D arrays (T, nₑ, n_H or ρ, v) and the grid. It works directly on arrays from [bifrost-proto](https://github.com/dnobrega/bifrost-proto), which are Fortran-ordered, in Mm and km/s.

Everything that runs per cell runs in a single Numba kernel, one column at a time:
- adaptive refinement;
- interpolation of the table;
- density weighting;
- line widths;
- analytic moments;
- spectrum;
- contribution-height metrics;
- optional absorption.

No 3D temporary arrays are created.

## Installation

```bash
pip install git+https://github.com/dnobrega/thinsynthesis-proto.git
```

For development:

```bash
git clone https://github.com/dnobrega/thinsynthesis-proto.git
cd thinsynthesis-proto
pip install -e ".[test]"
pytest
```

Requirements: `numpy` and `numba`. Reading CHIANTI `.sav` tables also needs `scipy`, and saving to HDF5 needs `h5py`.

## What it computes

For every cell along the line of sight (LOS), the emissivity is

    ε = W(nₑ, n_H) · R(nₑ, T)

- R is your table, interpolated bilinearly in (log nₑ, log T). It must include every factor except the density weight. For a CHIANTI line, that means R = Ab · G(T, nₑ).
- W is the density weight, chosen with `weight=`. The default is nₑ·n_H.

Each column then gives:

| output | definition | when |
|---|---|---|
| `M0` | Σ ε·dl, the integrated signal | always |
| `M1` | Σ ε·dl·v_D / M0, the emission-weighted Doppler velocity [km/s] | a velocity `v` is passed |
| `M2` | √(Σ ε·dl·(σ² + v_D²) / M0 − M1²), the width [km/s] | a velocity `v` is passed |
| `I`, `v`, `wavelength` | spectral cube Σ ε·dl·φ(v; v_D, σ) [M0 units per km/s] on the velocity axis `v` | `kind="line"` and `cube=True` |
| `z_peak`, `z_mean`, `z_lo`, `z_hi`, `frac_band` | where along the LOS the signal comes from | `metrics=True` |
| `tau` | total optical depth | `alpha` is passed |

- v_D = −observer_side · v is the Doppler velocity, positive for a redshift.
- σ² = k_B T/m + ξ² + σ_instr² is the Gaussian width. Its thermal part needs the ion mass `m_u`, so it exists only for lines.
- The units of M0 are [R]·[W]·cm. For the default weight that is [R]·cm⁻⁵: erg cm⁻² s⁻¹ sr⁻¹ for a line in erg cm³ s⁻¹ sr⁻¹, or DN s⁻¹ pix⁻¹ for an AIA response in DN cm⁵ s⁻¹ pix⁻¹. `res.info["units"]` gives the result as text.

## Use cases

The kind of response decides what you get:

| | `Response.line` | `Response.band` |
|---|---|---|
| typical table | a spectral line: Ab · G(T, nₑ) | an imager channel, a filter, a test response, EM in a T bin |
| needs | `m_u`, and the velocity `v` in `synthesize` | nothing else; `v` is optional |
| M0 | yes | yes |
| M1, M2 | yes, with thermal + `xi` + `instr` width | only if `v` is passed; width without the thermal part |
| spectral cube `I(v)` | yes (or `cube=False` for moments only) | no |

The examples below assume 3D arrays `T`, `ne`, `nh` and `uz`, plus the LOS cell centres `z` and widths `dz` in Mm. The section [With bifrost-proto](#with-bifrost-proto) shows where they come from.

### 1. A spectral line: cube and moments

```python
from thinsynthesis import Response, synthesize

line = Response.line(logT, G, logne, m_u=15.999, lambda0=1031.912, units="erg cm3 s-1 sr-1", name="O VI 1031")
res = synthesize(line, T, ne, uz, nh=nh, coord=z, dl=dz, dv=1.0, xi=0.0, instr=0.0)

res.M0  # erg cm-2 s-1 sr-1
res.M1, res.M2  # km/s
res.I  # (nx, ny, nv) cube, erg cm-2 s-1 sr-1 (km/s)-1, same memory order as T
res.v  # (nv,) km/s, > 0 = redshift
res.wavelength  # (nv,) lambda0 * (1 + v/c), in Angstrom here
```

What each argument of `Response.line` does:

- **`logT`** (n_T,): the log₁₀ T [K] axis, strictly increasing. It can be non-uniform.
- **`G`** (n_ne, n_T): the table R(nₑ, T). The emissivity of a cell is nₑ·n_H·G, so G must already include the elemental abundance. CHIANTI's `ch_synthetic, /goft` does **not** include it. For a table stored as (n_T, n_ne), pass `order="T_ne"`. For a density-independent line, give a 1D G with shape (n_T,) and no `logne`.
- **`logne`** (n_ne,): the log₁₀ nₑ [cm⁻³] axis. Outside it, nₑ is clamped to the edge by default (`ne_outside`). Outside `logT`, R = 0 (`T_outside`).
- **`m_u=15.999`**: the mass of the emitting ion in amu, here oxygen. It is only used for the thermal width k_B T/m of every contribution, which enters M2 and the cube.
- **`lambda0=1031.912`**: the rest wavelength. It is optional and only used to return `res.wavelength = lambda0·(1 + v/c)` next to `res.v`. The velocities are computed without it.
- **`units`, `name`**: labels only. They go to `res.info["units"]` and `res.info["response"]` and never change the numbers.

Pass `cube=False` when only M0, M1 and M2 are needed. On a 512×512×453 snapshot this takes 0.27 s instead of 1.2 s with the cube.

A CHIANTI table saved from IDL (`save, density, temperature, table`) can be read directly. The abundance is applied once:

```python
line = Response.from_chianti_sav("o_6_1031.sav", m_u=15.999, abund_dex=8.69, lambda0=1031.912)
```

### 2. An imager channel (AIA, XRT, …)

```python
aia171 = Response.band(logT, R_table, logne, units="DN cm5 s-1 pix-1", ne_outside="zero", name="AIA 171")
res = synthesize(aia171, T, ne, nh=nh, coord=z, dl=dz)
res.M0  # DN s-1 pix-1; res.M1 = res.M2 = None, res.I = None
```

Passing the velocity as well adds two diagnostics, the emission-weighted LOS velocity and its spread:

```python
res = synthesize(aia171, T, ne, uz, nh=nh, coord=z, dl=dz)
res.M1  # km/s, Doppler velocity of the plasma seen by the channel
res.M2  # km/s, spread of LOS velocities (+ xi, instr); no thermal width
```

An imager cannot measure these quantities. They are properties of the model, useful to interpret the M0 map.

### 3. Designing or testing an instrument

Any table works. For example, a channel with a Gaussian response in log T, centred at log T = 6.2, with no density dependence:

```python
import numpy as np

logT = np.arange(4.0, 8.0, 0.01)
R = 1e-27 * np.exp(-0.5 * ((logT - 6.2) / 0.15) ** 2)  # DN cm5 s-1 pix-1
test = Response.band(logT, R, units="DN cm5 s-1 pix-1", name="test log T = 6.2")
res = synthesize(test, T, ne, nh=nh, coord=z, dl=dz)
```

The weight does not have to be nₑ·n_H:
- **`weight="ne2"`**: for example, R = 1 inside a temperature bin and 0 outside gives the emission measure ∫nₑ² dl of that bin. R is interpolated linearly, so the edges of the bin are smoothed over one step of the `logT` axis; use a fine axis.
- **`weight="none"`**: the table is already an emissivity per unit volume.

### With bifrost-proto

bifrost-proto returns F-ordered arrays in Mm and km/s, with z pointing up. They can be passed as they are: they are not copied and the maps come out F-ordered.

```python
from bifrost_proto import BifrostData
from bifrost_proto.responses import InstrumentResponseTable

from thinsynthesis import Response, synthesize

dd = BifrostData("run", fdir="/path/to/run")
zsel = slice(0.0, None)  # heights >= 0 Mm
T, ne, nh = (dd.get_var(q, snap, z=zsel) for q in ("tg", "ne", "nh"))
uz = dd.get_var("u_z", snap, z=zsel, centered=True)  # km/s, z upwards
z = dd.get_z(z=zsel)  # Mm; dl defaults to |gradient(z)|

t = InstrumentResponseTable("aia171")
aia171 = Response.band(t.logt, t.table, t.logne, ne_outside="zero")
res = synthesize(aia171, T, ne, uz, nh=nh, coord=z)  # observer above the box (observer_side=+1)
res.M0  # DN s-1 pix-1, equal to bifrost-proto's aia171 integrated along z
res.M1, res.M2  # km/s, because uz was passed
```

For another LOS, pass `los="x"` with `coord=x` and the matching velocity `u_x`.

## Inputs and conventions

| quantity | argument | units |
|---|---|---|
| temperature | `T` | K |
| electron density | `ne` | cm⁻³ |
| hydrogen density | `nh`, or `rho` with `grph` (n_H = ρ/grph is computed on the fly) | cm⁻³; g cm⁻³ and g |
| velocity along the LOS axis | `v` | km s⁻¹ |
| absorption coefficient (optional) | `alpha` | cm⁻¹ |
| LOS cell centres and widths | `coord`, `dl` (default \|∇coord\|) | `length_unit`: `"Mm"` (default), `"km"` or `"cm"` |

- **Memory layout.** 3D inputs can be C-ordered, F-ordered or strided views (slices, transposes), in float32 or float64. They are never copied or modified. Outputs follow the layout of `T`: F in gives F out, as bifrost-proto expects. Internally the kernel parallelises over the transverse axis with the largest stride and reads tiles of 64 columns along contiguous memory.
- **Observer and sign.** The observer sits at the `observer_side` end of the LOS axis. The default `+1` means above the box for `los="z"` with z pointing up. The Doppler velocity is v_D = −observer_side · v, so v_D > 0 is a redshift. The cube and M1 use the same sign.
- **Integration rule.** The rule is cell-centred: every cell contributes ε·dl with its own width. **Refinement** is triggered by jumps in log₁₀T between neighbouring cells that exceed `refine_dlogT` (0.05 dex) and overlap the response temperature band. Such a cell is split into ⌈jump/refine_dlogT⌉ sub-cells, at most `n_sub_max`. Inside the sub-cells, T, nₑ, n_H and α are interpolated log-linearly and v linearly. The criterion is in dex per cell, so it does not depend on the length unit or the grid stretching. The sub-cell widths always add up to dl, so a smooth atmosphere gives the same integral with or without refinement. Neighbours wrap around for x/y (`periodic` defaults to True for those axes).
- **Response tables.** The table is either R(T), with shape (n_T,), or R(nₑ, T), with shape (n_ne, n_T); pass `order="T_ne"` for the transposed layout. The orientation is **never guessed from the shape**: square tables, such as the 101×101 CHIANTI ones, would be ambiguous. Axes can be uniform (constant-time lookup) or non-uniform (binary search). Beyond the axes, R is 0 outside T and nₑ is clamped by default; both can be changed with `T_outside` and `ne_outside` (`"zero"` or `"clamp"`). The density weight is `weight=`:
  - `"ne_nh"` (default) for lines and instruments;
  - `"ne2"`;
  - `"ne"`;
  - `"nh"`;
  - `"none"`, when the table is already an emissivity.
- **CHIANTI.** `Response.from_chianti_sav(path, m_u=..., abund_dex=...)` reads tables built with `ch_synthetic, /goft`. That G(T) contains neither the elemental abundance nor n_H/nₑ, so the abundance is applied once and the weight is nₑ·n_H.
- **Line profile.** The profile is a Gaussian with σ² = k_B T/m + ξ² + σ_instr². With `profile="sample"` it is sampled at the bin centres using a Gaussian recurrence, which needs only three `exp` calls per contribution. With `profile="bin"` it is integrated over each bin with `erf`, which conserves flux even when σ ≲ dv. M0, M1 and M2 are computed analytically from the contributions, so they do not depend on dv. With the default `v_range=None`, the velocity axis covers every cell in the response temperature band.
- **Absorption (experimental).** If `alpha` (cm⁻¹) is given, each contribution is attenuated by exp(−τ) towards the observer. The attenuation is exact for a source that is constant inside the sample: (1−e^{−Δτ})/Δτ. It is a grey continuum, the same at every velocity, and `res.tau` returns the total optical depth. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Validation

The test suite (`pytest`) covers:
- **Exact solutions:**
  - an isothermal column (M0, M1, M2 and the moments of the cube);
  - an exponential T(z) with refinement;
  - a decreasing coordinate;
  - a uniform slab with absorption, observed from both sides;
  - contribution quantiles.
- **A slow, independent pure-Python reference** run on random stretched boxes, with and without refinement, for x, y and z.
- **Layout independence**: C, F, strided, transposed and float64 inputs give identical results.
- **Response tables**: interpolation, non-uniform axes, the outside-the-table policies and the orientation checks.

On a 512×512×453 Bifrost snapshot read with bifrost-proto, M0 for AIA 171 matches bifrost-proto's own `aia171` emissivity integrated along z to 2.6×10⁻⁶ relative. Timings are in [bench/RESULTS.md](bench/RESULTS.md).

## License and citation

BSD 3-Clause ([LICENSE](LICENSE)). Please cite the repository using [CITATION.cff](CITATION.cff).
