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

## Quick start

### A spectral line

```python
import numpy as np
from thinsynthesis import Response, synthesize

# R(ne, T) on log10 axes, e.g. a CHIANTI G(T, ne) multiplied by the abundance
line = Response.line(logT, G, logne, m_u=15.999, lambda0=1031.912,
                     units="erg cm3 s-1 sr-1", name="O VI 1031")

res = synthesize(line, T, ne, uz, nh=nh, los="z", coord=z_Mm, dl=dz_Mm,
                 dv=1.0, xi=0.0, instr=0.0, metrics=True)

res.I      # (nx, ny, nv) spectral cube, same memory order as T
res.v      # Doppler velocity [km/s], > 0 = redshift (away from the observer)
res.M0     # integrated intensity
res.M1     # Doppler shift [km/s]
res.M2     # line width [km/s]
res.wavelength                 # Angstrom, since lambda0 was given
res.z_mean, res.z_lo, res.z_hi  # contribution heights
```

### A broad-band instrument channel

```python
aia171 = Response.band(logT, R_table, logne, units="DN cm5 s-1 pix-1",
                       ne_outside="zero", name="AIA 171")
res = synthesize(aia171, T, ne, nh=nh, los="z", coord=z_Mm, dl=dz_Mm)
res.M0     # DN s-1 pix-1 (no velocity needed)
```

### With bifrost-proto

```python
from bifrost_proto import BifrostData
from bifrost_proto.responses import InstrumentResponseTable

dd = BifrostData("run", fdir="/path/to/run")
zsel = slice(0.0, None)                               # heights >= 0 Mm
T, ne, nh = (dd.get_var(q, snap, z=zsel) for q in ("tg", "ne", "nh"))
uz = dd.get_var("u_z", snap, z=zsel, centered=True)   # km/s, z upwards
z = dd.get_z(z=zsel)                                  # Mm

t = InstrumentResponseTable("aia171")
aia171 = Response.band(t.logt, t.table, t.logne, ne_outside="zero")
res = synthesize(aia171, T, ne, nh=nh, coord=z)       # F arrays in, F maps out
```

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
