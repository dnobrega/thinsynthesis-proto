# Benchmark on a Bifrost snapshot

**Data.** Snapshot `mn4_np3d_10g_8mm_000`, 512×512×512 cells, read with bifrost-proto 0.1.47 (`bench/load_bifrost_proto.py`). Only heights z ≥ 0 are kept, which leaves 512×512×453 cells. The fields are `tg`, `ne`, `nh` and the centred `u_z` / `u_x`. They arrive F-ordered, in Mm and km/s.

**Machine.** 18 threads, NumPy 2.4.6, Numba 0.65.1.

**Method.** Each case runs in its own process (`bench/bench.py`). Numba is warmed up with an array of the same memory layout, so compilation is not timed. "Extra" memory is the peak RSS during the call, sampled every 2 ms by a separate process, minus the RSS just before the call; the inputs, 1.9 GB, are not counted.

**Cases:**
- **line**: a synthetic transition-region line, G(T, nₑ) peaking at log T = 5.45 (O VI-like), with dv = 1 km/s and `crop_rel=1e-6`. The profile is `bin` (the default) unless noted;
- **moments**: the same line with `cube=False`;
- **aia171**: the bifrost-proto AIA 171 response table as a `band` response;
- **old**: `spectral_cube_fused.synthesize_fused` from spectral-cube-proto, the previous prototype (measured with 0.1.0).

## Version 0.3.0

Same cases and method. Times and memory are unchanged with respect to 0.2.0 within the run-to-run scatter:

| case | layout | LOS | time | of which velocity-axis pass | extra memory |
|---|---|---|---|---|---|
| line (cube + moments) | F | z | 1.45–1.50 s | 0.28–0.29 s | 0.28 GB |
| line | C | z | 1.35–1.37 s | 0.23 s | 0.28 GB |
| line | F | x | 1.42 s | 0.22 s | 0.24 GB |
| line | C | x | 1.58 s | 0.33 s | 0.25 GB |
| moments only | F | z | 0.28 s | — | 0.02 GB |
| aia171 (band) | F | z | 0.25 s | — | 0.01–0.02 GB |

- Σ I·dv / Σ M0 is now 0.99999974 along z (0.9999995 in 0.2.0), because the sampled profiles extend two bins beyond ±5σ.
- The velocity-axis pass no longer computes the moments, which did not change its time. Its cost is building the samples (table lookup, logarithms and exponentials), the same work as a moments-only run.
- The validation of the raw cell values does not show in the timings.

## Version 0.2.0

| case | layout | LOS | time | of which velocity-axis pass | extra memory |
|---|---|---|---|---|---|
| line (cube + moments) | F | z | 1.45–1.49 s | 0.29–0.31 s | 0.28 GB (cube 0.18 GB) |
| line, `profile="sample"` | F | z | 1.44–1.55 s | 0.29 s | 0.28 GB |
| line | C | z | 1.36–1.38 s | 0.23–0.25 s | 0.28 GB |
| line | F | x | 1.45 s | 0.23 s | 0.24 GB |
| line | C | x | 1.52 s | 0.31 s | 0.24 GB |
| moments only | F | z | 0.28–0.29 s | — | 0.02 GB |
| moments only | C | z | 0.24 s | — | 0.02 GB |
| aia171 (band) | F | z | 0.24–0.26 s | — | 0.01–0.02 GB |

Σ I·dv / Σ M0 over the whole cube is 0.9999995 along z and 0.9999989 along x. The remainder is the truncation of every Gaussian at ±5σ.

Compared with 0.1.0:
- The cube case is about 0.25 s slower. That is the moments-only pass that now builds the velocity axis from the contributions themselves; it is skipped when `v_range` is given. The axis has the same 172 bins here, because in this snapshot the old temperature-band estimate happened to cover all the emission; the cases where it did not are in `tests/test_robustness.py`.
- `bin`, now the default, costs the same as `sample`. The first `erf` implementation took 15 s for this case.
- Moments only and AIA 171 are unchanged.

## Version 0.1.0

| case | layout | LOS | time | extra memory |
|---|---|---|---|---|
| line (cube + moments), `profile="sample"` | F | z | 1.20–1.31 s | 0.26 GB (cube 0.18 GB) |
| line | C | z | 1.08–1.14 s | 0.26 GB |
| line | F | x | 1.11 s | 0.23 GB |
| line | C | x | 1.33 s | 0.23 GB |
| moments only | F | z | 0.27 s | 0.02 GB |
| moments only | C | z | 0.22 s | 0.02 GB |
| aia171 (band) | F | z | 0.24–0.25 s | 0.01 GB |
| old prototype | F | z | 1.47–1.48 s | 0.79 GB* |
| old prototype | C | z | 1.08–1.16 s | 0.79 GB* |
| old prototype | F | x | 1.09 s | 0.75 GB* |

\* Of this, 0.48 GB is the nₑ·n_H array that the old interface needs. thinsynthesis computes the weight on the fly.

## Cross-validation with bifrost-proto

For AIA 171, M0 (DN s⁻¹ pix⁻¹) was compared with bifrost-proto's `aia171` emissivity integrated as Σ ε·dz, over pixels with M0 > 10⁻³·max:

- 0.2.0: maximum relative difference 3.8×10⁻⁵, median 3.3×10⁻⁵;
- 0.1.0: maximum 2.6×10⁻⁶, median 3.4×10⁻⁸.

The change comes from the table lookup. Since 0.2.0, thinsynthesis takes bounds and weights from the tabulated nodes and reproduces the table exactly at every node. bifrost-proto, like thinsynthesis 0.1.0, assumes an exactly uniform axis; the AIA axes are stored with float32 rounding (steps of 0.0499997 to 0.0500002), so at the nodes it deviates from the tabulated values by up to 1.9×10⁻⁵.

For the line case with `refine=False`, thinsynthesis 0.1.0 and the old prototype agree to 1.2×10⁻⁷ in M0, 1×10⁻⁶ km/s in M1 and 8×10⁻⁸ in M2. With refinement on, M0 differs by up to 1 % between the two. The old criterion was |Δlog T|/Δz > 0.05 dex/km, which hardly ever refined on this grid. The new one, |Δlog T| > 0.05 dex per cell, refines the transition region.

## Reproduce

```bash
python bench/load_bifrost_proto.py RUN_DIR mn4_np3d_10g_8mm 0 CACHE 0.0
python bench/bench.py CACHE line --order F --los z
python bench/bench.py CACHE aia171
```

`RUN_DIR` must contain `tabparam.in` and the EOS tables, as bifrost-proto expects.
