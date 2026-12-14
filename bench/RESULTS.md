# Benchmark on a Bifrost snapshot

**Data.** Snapshot `mn4_np3d_10g_8mm_000`, 512×512×512 cells, read with bifrost-proto 0.1.47 (`bench/load_bifrost_proto.py`). Only heights z ≥ 0 are kept, which leaves 512×512×453 cells. The fields are `tg`, `ne`, `nh` and the centred `u_z` / `u_x`. They arrive F-ordered, in Mm and km/s.

**Machine.** 18 threads, NumPy 2.4.6, Numba 0.65.1.

**Method.** Each case runs in its own process (`bench/bench.py`). Numba is warmed up with an array of the same memory layout, so compilation is not timed. "Extra" memory is the peak RSS during the call, sampled every 2 ms by a separate process, minus the RSS just before the call; the inputs, 1.9 GB, are not counted.

**Cases:**
- **line**: a synthetic transition-region line, G(T, nₑ) peaking at log T = 5.45 (O VI-like), with dv = 1 km/s and `crop_rel=1e-6`;
- **moments**: the same line with `cube=False`;
- **aia171**: the bifrost-proto AIA 171 response table as a `band` response;
- **old**: `spectral_cube_fused.synthesize_fused` from spectral-cube-proto, the previous prototype.

| case | layout | LOS | time | extra memory |
|---|---|---|---|---|
| line (cube + moments) | F | z | 1.20–1.31 s | 0.26 GB (cube 0.18 GB) |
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

- maximum relative difference: 2.6×10⁻⁶;
- median relative difference: 3.4×10⁻⁸.

For the line case with `refine=False`, thinsynthesis and the old prototype agree to 1.2×10⁻⁷ in M0, 1×10⁻⁶ km/s in M1 and 8×10⁻⁸ in M2. With refinement on, M0 differs by up to 1 % between the two. The old criterion was |Δlog T|/Δz > 0.05 dex/km, which hardly ever refined on this grid. The new one, |Δlog T| > 0.05 dex per cell, refines the transition region.

## Reproduce

```bash
python bench/load_bifrost_proto.py RUN_DIR mn4_np3d_10g_8mm 0 CACHE 0.0
python bench/bench.py CACHE line --order F --los z
python bench/bench.py CACHE aia171
```

`RUN_DIR` must contain `tabparam.in` and the EOS tables, as bifrost-proto expects.
