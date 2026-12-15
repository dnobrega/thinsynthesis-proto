# thinsynthesis-proto

**Optically thin synthesis from 3D simulations with any response function R(T, nₑ).**

`thinsynthesis` integrates

    I = ∫ W(nₑ, n_H) · R(nₑ, T) · φ(v) dl

along a Cartesian line of sight. R is a table that you supply. It can be a CHIANTI contribution function of a spectral line, the temperature response of an imager channel, or a made-up response used to test an instrument design. The package does not depend on any simulation code: you pass the 3D arrays (T, nₑ, n_H or ρ, v) and the grid.


**Author:** 
- Daniel Nóbrega-Siverio (Université Paris-Saclay, CEA, AIM; Rosseland
Centre for Solar Physics, University of Oslo).

**Contributors:**

- Claude Opus 5.5 (Anthropic), AI assistant: code development, bug fixes, testing,
  packaging and documentation.
- ChatGPT 6.2 (OpenAI), AI assistant: code review, numerical optimization,
  code review and documentation.

## Features
Everything that runs per cell runs in a single Numba kernel, one column at a time:
- adaptive refinement;
- interpolation of the table;
- density weighting;
- line widths;
- analytic moments;
- spectrum;
- contribution-height metrics;
- optional continuum absorption: a given α, or EUV photoionisation of H I, He I and He II.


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
| `tau` | total optical depth | `alpha` or `opacity` is passed |

- v_D = −observer_side · v is the Doppler velocity, positive for a redshift.
- σ² = k_B T/m + ξ² + σ_instr² is the Gaussian width. Its thermal part needs the ion mass `m_u`, so it exists only for lines.
- The units of M0 are [R]·[W]·cm. For the default weight that is [R]·cm⁻⁵: erg cm⁻² s⁻¹ sr⁻¹ for a line in erg cm³ s⁻¹ sr⁻¹, or DN s⁻¹ pix⁻¹ for an AIA response in DN cm⁵ s⁻¹ pix⁻¹. `res.info["units"]` gives the result as text.

## Quick start

The kind of response decides what you get:

| | `Response.line` | `Response.band` |
|---|---|---|
| typical table | a spectral line: Ab · G(T, nₑ) | an imager channel, a filter, a test response, EM in a T bin |
| needs | `m_u`, and the velocity `v` in `synthesize` | nothing else; `v` is optional |
| M0 | yes | yes |
| M1, M2 | yes, with thermal + `xi` + `instr` width | only if `v` is passed; width without the thermal part |
| spectral cube `I(v)` | yes (or `cube=False` for moments only) | no |

The examples below assume 3D arrays `T`, `ne`, `nh` and `uz`, plus the LOS cell centres `z` in Mm (cell faces default to the midpoints between centres). The section [With bifrost-proto](#with-bifrost-proto) shows where they come from.

### 1. A spectral line: cube and moments

```python
from thinsynthesis import Response, synthesize

line = Response.line(logT, G, logne, m_u=15.999, lambda0=1031.912, units="erg cm3 s-1 sr-1", name="O VI 1031")
res = synthesize(line, T, ne, uz, nh=nh, coord=z, dv=1.0, xi=0.0, instr=0.0)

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

Pass `cube=False` when only M0, M1 and M2 are needed. On a 512×512×453 snapshot this takes 0.28 s instead of 1.45 s with the cube.

A CHIANTI table saved from IDL (`save, density, temperature, table`) can be read directly. `abund_dex` (log₁₀ abundance with H = 12) is required, because `/goft` tables do not include it; pass `abund_dex=None` only if your saved table already does:

```python
line = Response.from_chianti_sav("o_6_1031.sav", m_u=15.999, abund_dex=8.69, lambda0=1031.912)
```

### 2. An imager channel (AIA, XRT, …)

**Check how the table is normalised.** Two conventions with identical units are in use:
- signal = nₑ·n_H·R: the bifrost-proto tables, which declare it in their metadata (`response_definition`). Use the default `weight="ne_nh"`.
- signal = nₑ²·R, i.e. R per unit EM = ∫nₑ² dl, as returned for instance by `aia_get_response(/temp)` in SolarSoft. Use `weight="ne2"`.

Mixing them up changes the intensity by the factor n_H/nₑ ≈ 0.85 (15 %) in a fully ionised plasma.

The bifrost-proto tables can be loaded with their weight and units read from the metadata:

```python
aia171 = Response.from_bifrost_proto("aia171")  # weight="ne_nh", R = 0 outside both axes
```

With a table of your own:

```python
aia171 = Response.band(logT, R_table, logne, units="DN cm5 s-1 pix-1", ne_outside="zero", name="AIA 171")
res = synthesize(aia171, T, ne, nh=nh, coord=z)
res.M0  # DN s-1 pix-1; res.M1 = res.M2 = None, res.I = None
```

Passing the velocity as well adds two diagnostics, the emission-weighted LOS velocity and its spread:

```python
res = synthesize(aia171, T, ne, uz, nh=nh, coord=z)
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
res = synthesize(test, T, ne, nh=nh, coord=z)
```

The weight does not have to be nₑ·n_H:
- **`weight="ne2"`**: for example, R = 1 inside a temperature bin and 0 outside gives the emission measure ∫nₑ² dl of that bin. R is interpolated linearly, so the edges of the bin are smoothed over one step of the `logT` axis; use a fine axis.
- **`weight="none"`**: the table is already an emissivity per unit volume.

### With bifrost-proto

bifrost-proto returns F-ordered arrays in Mm and km/s, with z pointing up. They can be passed as they are: they are not copied and the maps come out F-ordered.

```python
from bifrost_proto import BifrostData

from thinsynthesis import Response, synthesize

dd = BifrostData("run", fdir="/path/to/run")
zsel = slice(0.0, None)  # heights >= 0 Mm
T, ne, nh = (dd.get_var(q, snap, z=zsel) for q in ("tg", "ne", "nh"))
uz = dd.get_var("u_z", snap, z=zsel, centered=True)  # km/s, z upwards
z = dd.get_z(z=zsel)  # Mm; cell faces default to the midpoints

aia171 = Response.from_bifrost_proto("aia171")  # same table as InstrumentResponseTable("aia171")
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
| absorber populations (optional) | `opacity=Opacity.bf_h_he(λ, n_HI=…, n_HeI=…, n_HeII=…)` | Å; cm⁻³ |
| LOS cell centres, and faces or widths | `coord`, and optionally `faces` (n+1 values) or `dl` | `length_unit`: `"Mm"` (default), `"km"` or `"cm"` |

- **Memory layout.** 3D inputs can be C-ordered, F-ordered or strided views (slices, transposes), in float32 or float64. They are never copied or modified. Outputs follow the layout of `T`: F in gives F out, as bifrost-proto expects. Internally the kernel parallelises over the transverse axis with the largest stride and reads tiles of 64 columns along contiguous memory.
- **Observer and sign.** The observer sits at the `observer_side` end of the LOS axis. The default `+1` means above the box for `los="z"` with z pointing up. The Doppler velocity is v_D = −observer_side · v, so v_D > 0 is a redshift. The cube and M1 use the same sign.
- **Cells.** Cell k spans its two faces. By default the faces are the midpoints between centres, and the end cells are mirrored, so the widths equal |∇coord|. On a stretched grid a cell is then not symmetric about its centre, and the faces, not the centre, fix the sub-cell positions and the contribution metrics. You can pass your own `faces` (for example the staggered grid of the simulation), or `dl`, in which case cells are centre ± dl/2; on stretched grids such cells overlap or leave gaps, so `faces` is preferred.
- **Integration rule.** The rule is cell-centred: every cell contributes ε·dl with its own values and width. **Refinement** is triggered by jumps in log₁₀T between neighbouring cells that exceed `refine_dlogT` (0.05 dex) and overlap the temperature support of the response, `Response.logT_band()`: the interval where the interpolated R can exceed 10⁻³ of its maximum (`band_frac`). Its ends are the points where the interpolated table crosses that threshold, so inserting a collinear node does not change it; with `T_outside="clamp"` it extends to infinity on a side where the table ends above the threshold. Such a cell is split into ⌈jump/refine_dlogT⌉ sub-cells, at most `n_sub_max`. Inside the sub-cells, T, nₑ and n_H are interpolated log-linearly and v linearly. Absorbers (α or each population) instead take a conservative, slope-limited linear profile, so the sub-cells hold exactly the cell content nₖ·Δsₖ (see *Absorption*). `conserve_density=True` uses the same profile for nₑ and n_H in the emission. The criterion is in dex per cell, so it does not depend on the length unit or the grid stretching. The sub-cells split the cell between its faces, each sample is taken at the sub-cell midpoint (interpolated from the centre towards the neighbour on that side), and the widths add up to dl, so a smooth atmosphere gives the same integral with or without refinement. Neighbours wrap around for x/y (`periodic` defaults to True for those axes); across the periodic boundary the centre-to-centre distance is taken from the faces (last centre to its outer face plus first outer face to first centre), so the result does not depend on where the periodic array starts.
- **Response tables.** The table is either R(T), with shape (n_T,), or R(nₑ, T), with shape (n_ne, n_T); pass `order="T_ne"` for the transposed layout. The orientation is **never guessed from the shape**: square tables, such as the 101×101 CHIANTI ones, would be ambiguous. Axes can be uniform (constant-time index guess) or non-uniform (binary search); in both cases the bounds and the interpolation weights use the tabulated nodes, so float32 axes from IDL are reproduced exactly at every node. Negative values are rejected. Beyond the axes, R is 0 outside T and nₑ is clamped by default; both can be changed with `T_outside` and `ne_outside` (`"zero"` or `"clamp"`). The density weight is `weight=`:
  - `"ne_nh"` (default) for lines and instruments;
  - `"ne2"`;
  - `"ne"`;
  - `"nh"`;
  - `"none"`, when the table is already an emissivity.
- **CHIANTI.** `Response.from_chianti_sav(path, m_u=..., abund_dex=...)` reads tables built with `ch_synthetic, /goft`. That G(T) contains neither the elemental abundance nor n_H/nₑ, so `abund_dex` is required, the abundance is applied once and the weight is nₑ·n_H.
- **Line profile.** The profile is a Gaussian with σ² = k_B T/m + ξ² + σ_instr², truncated at ±`k_sigma`·σ (5 by default, e^(−12.5) ≈ 4×10⁻⁶ of the peak).
  - `profile="bin"` (default): the cube holds the average of each Gaussian over each bin, so Σ I·dv ≈ M0 for any `dv`, as long as the velocity range and the cuts (`k_sigma`, `eps_cut_rel`) retain the flux; with the automatic range only the ±`k_sigma`·σ truncation is lost. Resolved contributions (dv ≤ σ/4) are sampled with a Gaussian recurrence (three `exp` per contribution), two bins beyond the window and beyond ±`k_sigma`·σ, and corrected to bin averages once per column (Euler–Maclaurin in central differences, error ≤ 1.3×10⁻⁶ of the peak, also in the edge bins of a window that cuts the profile). Narrower ones use exact `erf` bin integrals. The cube is never negative: the ~10⁻⁸ ringing where a profile is truncated is clipped. It costs the same as `"sample"`.
  - `profile="sample"`: the Gaussian at the bin centres. It only conserves flux when dv ≲ σ; with dv = 100 km/s and a narrow line, Σ I·dv can be several times M0.
  - M0, M1 and M2 are computed analytically from the contributions, so they never depend on `dv`.
- **Velocity axis.** With the default `v_range=None`, a first moments-only pass finds, column by column, the velocity extent (centroid ± k_sigma·σ) of every contribution the cube will receive, so no emission falls outside the axis, whatever the table policy or the density weight. It adds about the cost of a moments-only run. Giving `v_range` skips it. `max_cube_gb` (8 by default) stops a cube that would be too large before it is allocated; it bounds the cube array only, so the peak also includes the per-thread scratch of the kernel (a few MB) and, with `crop_copy=True`, the cropped copy while the full cube still exists. `crop_rel` trims the empty ends of the axis, ignoring invalid (NaN) columns; the result is a view of the full buffer unless `crop_copy=True`.
- **Spectral units.** `res.I` is per km/s. `res.I_lambda()` returns it per unit of `lambda0` (I_λ = I_v·c/λ₀, a new array).
- **Invalid inputs.** Options are validated before any computation. Cell values are checked before any floor, logarithm or interpolation: T must be finite and > 0, nₑ, n_H, α and every absorber population finite and ≥ 0 (each population is checked on its own), and v finite. The grid (`coord`, `faces`, `dl`), the table axes, `lambda0`, `m_u` and `grph` must be finite (and positive where it applies) or are rejected before the run. A warning is issued if an `Opacity` is evaluated more than 1 % away from the response `lambda0` (assumed in Å). A column with any other value gives NaN in all its outputs (maps, cube, metrics, τ), with or without refinement, and does not affect the others; `res.info["n_invalid_columns"]` counts them. `ne` may be omitted (`None`) only for an R(T) table with weight `"nh"` or `"none"`.
- **Absorption.** A continuum opacity α [cm⁻¹], the same at every velocity of the line, attenuates each contribution towards the observer. Every sample adds Δτ = α·Δs, whether it emits or not, and each contribution is multiplied by exp(−τ in front)·(1−e^{−Δτ})/Δτ, which is exact for a source constant inside the sample. The attenuation is applied before the moments, the cube, the velocity axis and the metrics; `res.tau` is the total optical depth. Two ways to give α (exclusive):
  - `alpha=`: a 3D α in cm⁻¹ (grey continuum).
  - `opacity=Opacity.bf_h_he(wavelength_A, n_HI=…, n_HeI=…, n_HeII=…)`: bound-free absorption from the ground states of H I, He I and He II, α = Σᵢ σᵢ(λ)·nᵢ. The cross sections are the Verner et al. (1996, ApJ 465, 487) fits, evaluated once at `wavelength_A`; the populations are combined inside the kernel, so no 3D α is built. Every species with σ > 0 at that wavelength must be given or listed in `omit=` (e.g. `omit=("HeI", "HeII")` for H I alone), so an H-only result is never taken for H + He. Edges: H I 911.7 Å, He I 504.2 Å, He II 227.8 Å; He II absorbs at 193–211 Å but not at 284 or 304 Å. `res.info` records the model, the wavelength and the three cross sections. With bifrost-proto, n_HI = `n1` (H ground level), n_HeI = `nhe1`, n_HeII = `nhe2`. Only these three continua are included: no other continua, no line opacity, no stimulated emission or scattering.

  With bifrost-proto, for a run with non-equilibrium H and He (`do_hion = 1`, `do_helium = 1`), continuing the example of [With bifrost-proto](#with-bifrost-proto) (`dd`, `snap`, `zsel`, `T`, `ne`, `nh`, `uz`, `z`):

  ```python
  from thinsynthesis import Opacity, Response, synthesize

  fe12 = Response.from_chianti_sav(
      "goft_table_fe_12_195.1190.sav", m_u=55.845, abund_dex=7.50, lambda0=195.119
  )  # CHIANTI ch_synthetic, /goft table; abund_dex = log10 Fe abundance (H = 12)
  n_HI, n_HeI, n_HeII = (dd.get_var(q, snap, z=zsel, units="cgs") for q in ("n1", "nhe1", "nhe2"))
  op = Opacity.bf_h_he(195.119, n_HI=n_HI, n_HeI=n_HeI, n_HeII=n_HeII)

  res = synthesize(fe12, T, ne, uz, nh=nh, coord=z, opacity=op)
  res.M0, res.tau, res.info["opacity_sigma_HeI_cm2"]
  ```

  **Refined cells conserve the absorbers.** The simulation gives one value per cell, so the column of each absorber in the cell, nᵢ,ₖ·Δsₖ, is what is known. Refinement only decides where inside the cell that content sits. Each population (or α) takes a linear profile about the geometric centre of the cell, xₖ + s·(x − x_c), whose mean over the equal sub-cells is exactly xₖ; σ is applied after. The slope s is the smaller of the two one-sided slopes between cell centres when they have the same sign (minmod), zero at a local extremum or at an end of a non-periodic line of sight, and limited so that the values at the faces stay between the neighbouring cell values. So:
  - τ does not depend on `refine`, `refine_dlogT` or `n_sub_max`: it equals Σₖ αₖΔsₖ;
  - inside a monotone stretch, such as a transition region, the order is kept: emission on the hot side, H I on the cold side;
  - every value is positive and lies between the neighbouring cells: an empty neighbour gives no spike, an empty cell stays empty, and a cell that is a local maximum (e.g. an isolated cool blob) is uniform.

  Plain interpolation would not conserve the column (log-linear: a cell with neighbours ×100 and ÷100 holds about twice its column). Rescaled profiles do conserve it but can exceed the neighbours: 7n for a rescaled log-linear profile next to empty cells (0.4.0), 1.32n for a rescaled linear one (0.4.1).

  **`alpha=` and `opacity=` with refinement.** Both give the same τ, and with `refine=False` the same intensity. With refinement they can differ slightly: `alpha=` reconstructs the sum Σσᵢnᵢ, `opacity=` each species before adding them, and the slope limiter is not linear, so the absorbers can sit differently inside refined cells. It is a sub-cell discretisation, not physics. In the review test of 0.4.0 (H I in two cells, He I in the cell between, uniform α, τ = 3) both paths now agree exactly, because each species is at an extremum and stays uniform (9.9 % apart in 0.4.0, 2.2 % in 0.4.1). Results with `alpha=` and refinement changed in 0.4.0, 0.4.1 and 0.5.0 with respect to 0.3.0, which interpolated α log-linearly without conserving its column.

  **Contribution metrics with absorption.** Inside an absorbing sample the attenuated emission falls as exp(−Δτ·u) away from the observer-side face, so `z_mean`, `z_lo`/`z_hi` and `frac_band` integrate that profile instead of spreading the contribution uniformly. They are exact for a slab of any optical thickness, even when it is a single cell (uniform slab 0–1 with τ = 10, observer above: `z_mean` = 0.90005, 5–95 % = [0.70051, 0.99487], 63.2 % from the top tenth). `z_peak` is the centre of the sample with the largest mean contribution per unit length.

## Validation

The test suite (`pytest`) covers:
- **Exact solutions:**
  - an isothermal column (M0, M1, M2 and the moments of the cube);
  - an exponential T(z) with refinement;
  - a decreasing coordinate;
  - a uniform slab with absorption, observed from both sides, and the optically thin and thick limits;
  - H/He absorption: Verner cross sections against a reference table and at the edges, the 193 Å slab (τ = 0.20214904, emission ratio 0.90540545) by both paths, a He I/He II pair at 303.78 Å, a cold screen in front of or behind an emitting layer, τ independent of the refinement on a transition region, and σ = 0 giving back the thin result;
  - contribution quantiles and band fractions on stretched grids, and with absorption inside each sample (slab of any τ, one or many cells, both observers, both coordinate directions), including the quantiles 0 and 1 of an opaque sample;
  - bin-integrated profiles against exact `erf` integrals, and Σ I·dv = M0 for any `dv`.
- **A slow, independent pure-Python reference** run on random stretched boxes, with and without refinement, for x, y and z.
- **Layout independence**: C, F, strided, transposed and float64 inputs give identical results.
- **Response tables**: interpolation, non-uniform axes, float32 axes up to the last node, the outside-the-table policies and the orientation checks.
- **Robustness**: invalid options, non-finite inputs, cube memory limits, and emission that the old temperature-band velocity axis lost (clamped temperatures, dense cells weak in R).

On a 512×512×453 Bifrost snapshot read with bifrost-proto, M0 for AIA 171 matches bifrost-proto's own `aia171` emissivity integrated along z to 3.8×10⁻⁵ relative (median 3.3×10⁻⁵). The difference comes from bifrost-proto's lookup, which assumes an exactly uniform axis: at the table nodes it deviates from the tabulated values by up to 1.9×10⁻⁵, while thinsynthesis reproduces them exactly. Timings are in [bench/RESULTS.md](bench/RESULTS.md).

## License and citation

BSD 3-Clause ([LICENSE](LICENSE)). Please cite the repository using [CITATION.cff](CITATION.cff).


## References

- The smooth ground-state photoionization cross sections of H I, He I,
  and He II are evaluated using Equation (1) and Table 1 of
  [Verner et al. (1996)](https://doi.org/10.1086/177435).
  The He I fit is based on the absolute measurements of
  [Samson et al. (1994)](https://doi.org/10.1088/0953-4075/27/5/008).
- For comparison, see the alternative He I fit of
  [Yan et al. (1998)](https://doi.org/10.1086/305420),
  the absolute measurements of
  [Samson & Stolte (2002)](https://doi.org/10.1016/S0368-2048(02)00026-9),
  and the non-resonant calculations of
  [Stark & Saenz (2011)](https://doi.org/10.1088/0953-4075/44/3/035004).
  The implementation uses a smooth continuum and does not resolve
  individual autoionizing resonances.
- For the solar EUV absorption model, see
  [Anzer & Heinzel (2005)](https://doi.org/10.1086/427817).
  In their Equation (1), the neutral-helium term should read
  `sigma_HeI * N_HeI`.

## Acknowledgements

This research has been supported by the European Research Council through the
Synergy Grant number 810218 ("The Whole Sun", ERC-2018-SyG); by the Centre
National d'Etudes Spatiales (CNES) Solar Orbiter project; by the Research
Council of Norway through its Centres of Excellence scheme, project number
262622; and by grant CEX2025-001609-S, awarded to the Instituto de Astrofísica
de Canarias under the Severo Ochoa Centre of Excellence program and funded by
MICIU/AEI/10.13039/501100011033.
