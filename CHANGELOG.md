# Changelog

## 0.5.1

Changes after a performance review of 0.5.0.

**Fixed**
- Quantiles 0 and 1 inside an opaque sample were infinite: a slab with τ = 100 and `quantiles=(0, 1)` gave [−inf, 1] seen from above and [0, inf] from below, because the inverse of the in-sample distribution took log1p(−1) when the transmission rounded to zero. The inverse now returns the faces exactly at 0 and 1, and for the upper half it uses (1 − F) + F·e^(−Δτ), a sum of positive terms.
- The refinement band still depended on nodes below the threshold: adding the collinear node (5.0005, 0.0005) to [5, 6, 7] → [0, 1, 0] moved its lower end from 5 to 5.0005, and M0 of a column with log T = [5, 5.0004] and nₑ = [10¹², 10⁹] cm⁻³ went from 2.45×10²⁶ to 4.00×10²² (with `refine_dlogT=1e-4`). `logT_band()` now returns the points where the interpolated table crosses the threshold (5.001 and 6.999 for that triangle). They do not move when collinear nodes are inserted, and the table end, or infinity with `T_outside="clamp"`, is used only when the first or last node is above the threshold. On a 512×512×453 Bifrost snapshot this changes M0 by at most 0.08 % in a pixel for aia171 (2×10⁻⁶ in total) and 5×10⁻⁵ for an O VI-like line.

**Performance**
- A streaming kernel for M0 maps (no velocity, no metrics, no refinement) was measured against the general one: 229 → 177 ms without absorption and 280 → 224 ms with α, for a 512×512×453 snapshot (F order, LOS z, 18 threads). It is not included: the gain is 1.3× for a restricted case, and it would duplicate the validation, the table lookup, the weights and the attenuation of the general kernel. Recorded in the roadmap.

## 0.5.0

Changes after a review of 0.4.1.

**Fixed**
- Contribution metrics ignored the absorption inside each sample: a uniform slab with τ = 10 seen from above gave `z_mean` = 0.5, quantiles [0.05, 0.95] and 10 % from the top tenth, instead of 0.90005, [0.70051, 0.99487] and 63.2 %. `z_mean`, `z_lo`/`z_hi` and `frac_band` now integrate the exp(−Δτ·u) profile of each sample (stable for small and large Δτ). M0 and τ were already right.
- The refinement trigger depended on how R(T) was tabulated: a triangle on nodes [5, 6, 7] and the same function on [5, 5.5, 6, 7] gave M0 = 9.00×10²⁵ and 4.47×10²⁶ with refinement, because `logT_band()` kept only the nodes above threshold ([6, 6]). It now covers the support of the interpolated function, and extends to infinity on a clamped side.
- The 0.4.1 profile, a rescaled linear one, could exceed the neighbouring cells (1.32n for [0, n, 0]), which the changelog did not say. Absorbers (and nₑ, n_H with `conserve_density`) now use a slope-limited linear profile about the cell centre: conservative without rescaling, monotone, between the neighbouring cell values, uniform at an extremum. `alpha=` and `opacity=` now agree exactly in the review test of 0.4.0.
- Non-finite `coord`, table axes, `lambda0`, `m_u` or `grph`, and negative `lambda0` or `m_u`, are rejected instead of producing infinite axes or invalid columns.
- Lint failed with older ruff versions (12 findings with 0.12.0: lambda assignments, an import after `sys.path`, the name `I`). Fixed, with an explicit rule set in `pyproject.toml` and ruff pinned in CI.

**Added**
- A warning when an `Opacity` is evaluated more than 1 % away from the response `lambda0`.
- `info` records `refine`, `refine_dlogT`, `n_sub_max`, `band_frac`, `subcell_profile`, `xi`, `instr` and, with a cube, `dv`, `profile`, `k_sigma`, `eps_cut_rel`, `crop_rel` and `v_range`.
- `save_hdf5` records the filter in the attribute `compression` and also shuffles with Zstd. CI installs the `io` extra, so the HDF5 tests run.
- `bench/bench.py` records `absorber_inputs_GB`, reports `refine` as actually run, and sums the cube one plane at a time in float64 (no full-size float64 copy).

## 0.4.1

Changes after a review of 0.4.0.

**Fixed**
- An `Opacity` with a `None` population (e.g. `Opacity.grey(None)`) reached the kernel with a 1×1×1 placeholder and read out of bounds. Populations are now checked when the object is built and again in `synthesize`.
- Next to an empty cell, the rescaled log-linear sub-cell profile put the whole column of an absorber into one or two sub-cells, so M0 depended on the parity of the refinement (3 % between 7, 8 and 64 sub-cells in a three-cell test). Absorbers, and nₑ and n_H with `conserve_density=True`, now use a linear profile rescaled to the cell content: positive, bounded by the cell and neighbour values, and with no special case for zeros. The same test now varies by 0.07 %, and τ is still exact.
- The bifrost-proto example of the absorption section used undefined names; it now reads the populations with `dd.get_var(..., units="cgs")` and shows how the response is built.

**Changed**
- `alpha=` and `opacity=` can still differ with refinement, because one reconstructs the sum and the other each species; the difference in the review's test went from 9.9 % to 2.2 %. Documented, with the change of `alpha=` with respect to 0.3.0.
- Each sub-cell profile is computed once per cell and reused; the absorber scratch has one plane per active absorber.
- `bench/bench.py`: the absorption cases are labelled artificial and placed at 195.119 Å; `--no-refine` isolates the cost of reading the absorbers.

## 0.4.0

EUV continuum absorption by hydrogen and helium.

**Added**
- `Opacity.bf_h_he(wavelength_A, n_HI=..., n_HeI=..., n_HeII=..., omit=...)`: bound-free absorption from the ground states of H I, He I and He II, with the Verner et al. (1996) fits, passed as `synthesize(..., opacity=...)`. The cross sections are computed once in Python; the kernel combines up to three populations per sample, so no 3D α is built. Every species with σ > 0 must be given or explicitly omitted. `Opacity.grey(alpha)` wraps a given α.
- `sigma_bf_cm2(wavelength_A, species)` and `edge_wavelength_A(species)`.
- `info` records `opacity_model`, `opacity_species`, `opacity_wavelength_A`, `opacity_sigma_<species>_cm2` and `opacity_omitted` (scalars, saved as HDF5 attributes).
- `conserve_density=False`: optionally rescale the refined nₑ and n_H so that each cell keeps its content.
- `bench/bench.py --absorb {alpha,pops}` and `--conserve`.

**Changed**
- Refined sub-cells reconstruct absorbers conservatively: the log-linear shape of each population (or of α) is rescaled so that the cell keeps n·Δs, and σ is applied after. τ now equals Σₖ αₖΔsₖ exactly and does not depend on the refinement; before, log-linear α could change the column of a transition-region cell by a factor ~2. This also applies to `alpha=`.
- Attenuation factor computed as −expm1(−Δτ)/Δτ (no small-Δτ branch).
- Each absorber population is validated on its own (finite, ≥ 0).

## 0.3.0

Changes after a review of 0.2.0.

**Fixed**
- `profile="bin"` underestimated the edge bins of a velocity window that cuts the profile (−5 % in the first bin of a window starting at line centre) and could produce values of ~−3×10⁻⁸ of the peak. Resolved profiles are now sampled two bins beyond the window and beyond ±k_sigma·σ, so the per-column correction only sees real samples, and the residual ringing at truncations is clipped at zero.
- Periodic lines of sight with asymmetric cells depended on where the array starts (2.4 % in M0). The distance across the boundary now comes from the faces.
- One invalid column disabled `crop_rel` for the whole cube; the crop now ignores NaN spectra.
- Unphysical values went through: T = −inf with `T_outside="clamp"` gave a finite M0, and α < 0 amplified the emission. Raw cell values are now validated (T > 0; nₑ, n_H, α ≥ 0; all finite) before any floor or interpolation.

**Changed**
- T ≤ 0, negative densities and negative α invalidate the column (NaN outputs).
- `info["n_invalid_columns"]` replaces `info["n_nonfinite_columns"]`, which is kept as an alias.
- The velocity-axis pass only computes the column maximum and the velocity extent.

## 0.2.0

Changes after an external review of 0.1.0.

**Fixed**
- The automatic velocity axis could leave emission out of the cube. It was built from the temperature band of R and ignored the outside-the-table policy (`T_outside="clamp"`) and the density weight. A first moments-only pass now finds the velocity extent of every contribution the cube receives; Σ I·dv = M0 is tested.
- Uniform table axes stored in float32 could lose the last node (R = 0 at a valid temperature). Bounds and weights now use the tabulated nodes; the uniform case only guesses the index.
- `ne=None` was read out of bounds. It is now rejected unless the table is R(T) with weight `"nh"` or `"none"`, and then n_e is never read.
- Invalid options (`n_sub_max=0` crashed the process; `dv`, `v_range`, `observer_side`, `profile`, `k_sigma`, quantiles, …) are rejected before any computation.
- NaN/inf in T, nₑ, n_H, v or α no longer give a silent zero or a NaN τ next to a finite M0: the whole column is NaN, and `info["n_nonfinite_columns"]` counts such columns.
- Contribution metrics on stretched grids: cells now span explicit faces (midpoints by default, or `faces=`), so they neither overlap nor leave gaps.

**Changed**
- `profile="bin"` is the default. It is as fast as `"sample"` (bin averages from the sampled Gaussian with a per-column Euler–Maclaurin correction, `erf` only for narrow profiles) and conserves flux for any `dv`.
- `Response.from_chianti_sav` requires `abund_dex` (`None` only for tables that already include the abundance).
- Negative response tables are rejected.

**Added**
- `faces=` in `synthesize`; `Response.from_bifrost_proto(name)`, which reads the weight and units from the table metadata; `SynthesisResult.I_lambda()`; `max_cube_gb` and `crop_copy`.
- README: the two normalisations of instrument tables (nₑ·n_H vs nₑ²).


## 0.1.0

First version. It grows out of the spectral-cube-proto prototype.

- `Response`: R(T) or R(nₑ, T) tables on uniform or non-uniform log axes. Two kinds: `line` and `band`. Configurable density weight, explicit orientation and explicit policy outside the table. Includes a CHIANTI `.sav` reader.
- `synthesize`: a single Numba kernel per column. It does adaptive refinement in dex per cell, analytic moments, the spectrum (sampled or bin-integrated), contribution metrics and experimental grey absorption. Works with any memory layout (C, F or strided) without copies, and outputs follow the input layout.
- Analytic, reference, layout and response tests. A benchmark on a Bifrost snapshot read with bifrost-proto, including cross-validation against bifrost-proto's AIA 171 emissivity.
