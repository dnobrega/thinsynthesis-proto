# Roadmap

## Absorption along the line of sight

**Done.**
- Grey continuum absorption from a 3D α [cm⁻¹] (0.1.0).
- EUV bound-free absorption by H I, He I and He II from their populations, `Opacity.bf_h_he` (0.4.0): Verner et al. (1996) cross sections at one wavelength, populations combined in the kernel, conservative sub-cell reconstruction (τ independent of the refinement).

**Next steps:**
1. **Several wavelengths in one pass** (e.g. the AIA channels): read T, nₑ and the populations once and evaluate α_b = Σᵢ σᵢ,b·nᵢ per channel. This is where the populations path pays off; with a single λ, a precomputed 3D α costs the same.
2. **Effective cross sections for a band**, weighted with the instrument response and a reference spectrum, documented as an approximation.
3. **Populations from an ionisation table** (n_HI/n_H as a function of T, nₑ) when the simulation has none; for Bifrost runs without non-equilibrium H/He this is a model choice that must be explicit.
4. **Wavelength-dependent continuum.** Use κ(λ) across the line, which requires `lambda0`.
5. **Line self-absorption.** This is a frequency-dependent τ(v) and needs one opacity per velocity bin. The per-column sample arrays already hold μ and σ, so it can be added as an optional branch of the spectrum loop, with a cost of O(n_samples × n_v) per column.
6. **τ = 1 height maps**, alongside the contribution metrics.

## Performance

- **A direct path for images**: with `cube=False`, no velocity and no metrics, accumulate M0 (and τ, walking from the observer) without storing samples, widths and moments. To be measured against the generic kernel, which is memory-bound in this mode, before generalising.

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
