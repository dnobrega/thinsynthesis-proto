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

- **A direct path for images**: with `cube=False`, no velocity and no metrics, accumulate M0 (and τ, walking from the observer) without storing samples, widths and moments. Measured in 0.5.1 with a prototype limited to `refine=False`: 229 → 177 ms without absorption and 280 → 224 ms with α (512×512×453, F order, LOS z, 18 threads), 1.3×, with identical M0 and τ. The general kernel is therefore not purely memory-bound in this mode. Worth adding if it shares the table lookup, weights, validation and attenuation with the general kernel rather than copying them, and if it covers refinement (the default), checked against the general kernel for M0, τ and invalid columns in C/F order and the three LOS.
- **Tile size and work distribution**: the kernel uses tiles of 64 columns along the contiguous transverse axis, dealt cyclically to up to four chunks per thread. Try 32/64/128 and other chunk ratios, with emission spread evenly and concentrated in a few columns; change only for a reproducible gain in time and memory.
- **Absorber scratch in the input precision**: the populations are copied to a float64 tile (0.98 MB for 3 species and 64×640 cells, 0.49 MB in float32). Secondary to the cube memory.
- **Fixed velocity axis for time series**: `v_range` skips the first pass (19 % faster for a cube in the review's test) and gives every snapshot the same axis; the flux outside the window must then be checked.

## Responses

- **Several responses in one pass.** For example the six AIA channels, or a list of lines: the inputs are read once and only the table lookup is repeated. The gain has to be measured (1, 3 and 6 responses against separate calls with the same discretisation); refining the union of the cells that each response would refine can change the results with respect to separate calls.
- **Tables with a third axis**, such as photospheric radiation temperature or distance for coronal forbidden lines (`create_goft_tables_pcorona_rphot.pro`).
- **Interpolation in log R** as an option.

## Instrument design

- A spectral PSF that is not Gaussian, given as a tabulated kernel convolved with each contribution.
- A spatial PSF and pixel rebinning of the maps and the cube.
- Noise models (photon and read noise) with given exposure times and effective areas.

## Large cubes

- Writing the cube by blocks of rows straight to HDF5/Zarr, so a cube larger than memory can be produced (today `max_cube_gb` stops it before allocation). Start with a fixed `v_range` and a writer fed with finished blocks (a bounded queue if compression overlaps the computation); compare with the in-memory cube and measure the RSS peak and the write rate separately. At 640³, seven float32 inputs take 7.3 GB and a 2001-bin cube 3.3 GB more.
- Choosing the velocity axis before allocation from a flux threshold (today `crop_rel` trims after the run).

## Geometry

- Lines of sight that are not aligned with an axis. This needs resampling or ray-marching through the cube.
