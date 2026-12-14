# Changelog

## 0.1.0

First version. It grows out of the spectral-cube-proto prototype.

- `Response`: R(T) or R(nₑ, T) tables on uniform or non-uniform log axes. Two kinds: `line` and `band`. Configurable density weight, explicit orientation and explicit policy outside the table. Includes a CHIANTI `.sav` reader.
- `synthesize`: a single Numba kernel per column. It does adaptive refinement in dex per cell, analytic moments, the spectrum (sampled or bin-integrated), contribution metrics and experimental grey absorption. Works with any memory layout (C, F or strided) without copies, and outputs follow the input layout.
- Analytic, reference, layout and response tests. A benchmark on a Bifrost snapshot read with bifrost-proto, including cross-validation against bifrost-proto's AIA 171 emissivity.
