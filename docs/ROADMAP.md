# Roadmap

## Absorption along the line of sight

**Done (experimental).** Grey continuum absorption from a user-supplied 3D α [cm⁻¹]:
- The samples of each column are traversed from the observer side.
- Each contribution is multiplied by exp(−τ_before)·(1−e^{−Δτ})/Δτ.
- The total τ is returned.
- Refined sub-cells interpolate α log-linearly.
- The analytic slab tests cover both observer sides.

**Next steps:**
1. **Opacity tables instead of 3D α.** A second `Response`-like table κ(T, nₑ), or a table per unit density with weights `nh`, `rho` or `nhi`, evaluated inside the kernel so that no 3D α array is needed. The natural first use is EUV absorption by H I / He I / He II photoionisation (σ_bf(λ)·n_HI…). The neutral fractions can come from bifrost-proto (`n1`, `nhe1`, …) or from an ionisation table.
2. **Wavelength-dependent continuum.** Use κ(λ) across the line, which requires `lambda0`.
3. **Line self-absorption.** This is a frequency-dependent τ(v) and needs one opacity per velocity bin. The per-column sample arrays already hold μ and σ, so it can be added as an optional branch of the spectrum loop, with a cost of O(n_samples × n_v) per column.
4. **τ = 1 height maps**, alongside the contribution metrics.

## Responses

- **Several responses in one pass.** For example the six AIA channels, or a list of lines: the inputs are read once and only the table lookup is repeated. The kernel is limited by memory bandwidth in moments-only mode, so this is close to an N× speed-up.
- **Tables with a third axis**, such as photospheric radiation temperature or distance for coronal forbidden lines (`create_goft_tables_pcorona_rphot.pro`).
- **Interpolation in log R** as an option.

## Instrument design

- A spectral PSF that is not Gaussian, given as a tabulated kernel convolved with each contribution.
- A spatial PSF and pixel rebinning of the maps and the cube.
- Noise models (photon and read noise) with given exposure times and effective areas.

## Large cubes

- Writing the cube by blocks of rows straight to HDF5/Zarr, so a cube larger than memory can be produced (today `max_cube_gb` stops it before allocation).
- Choosing the velocity axis before allocation from a flux threshold (today `crop_rel` trims after the run).

## Geometry

- Lines of sight that are not aligned with an axis. This needs resampling or ray-marching through the cube.
