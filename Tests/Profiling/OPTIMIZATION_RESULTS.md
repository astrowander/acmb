# Deconvolution PSF optimization results

Implemented coarser configurable covariance keys, deterministic parallel kernel generation and memory-bounded reuse of complete prepared PSF fields.

## Behavior

- New default covariance-component tolerance: **0.5 pixel^2**, previously 0.001. Parameters and representative kernels remain full precision; only lookup keys are quantized. Models sharing a key differ by at most the configured tolerance in each covariance component, up to floating-point roundoff.
- New default memory limit: **256 MiB**. Each prepared field (index map, PSF objects and weights) must fit before kernel generation starts. The retained process-wide LRU also stays within the configured budget, including source-pixel snapshots. Images, solver buffers, temporary preparation/fitting data, allocator overhead and concurrent active fields are additional memory.
- When a field exceeds the budget, processing returns an actionable error rather than silently relaxing the requested tolerance or allocating unbounded kernels. On the full m22 image, 0.05, 0.1 and 0.25 steps exceeded the 256 MiB field budget; 0.5 fit.
- Representatives are selected in raster order. Only their independent kernel construction is parallelized with TBB; changing worker count does not change the pixels.
- Reuse checks dimensions, pixel format, detection settings, tolerance and an exact snapshot comparison of source bytes. It works across cloned preview inputs and rejects modified pixels. Background, intensity and iteration count do not invalidate preparation.
- DeconvWindow exposes PSF tolerance and cache MiB controls. Current save/load includes the new settings and keyframes. Legacy presets retain their previous 0.001 precision; they may need a coarser tolerance or a larger memory limit for large images.

## Release benchmark

Same i9-12900F / Windows 11 / MSVC x64 Release environment as RESULTS.md. Full native **1000 x 1000 RGB48 m22.tif**, eight iterations, background 1000, threshold 10%, minimum star size 5, maximum star size 40. Input decoding and output dumping are outside timing.

| Measurement | Before | After |
|---|---:|---:|
| Cold wall time | 68.408 s prior instrumented median; 64.047 s matched frozen-reference run | **23.692 s median, 3 cold runs** |
| Kernel count | 757,854 | **14,807** |
| Peak working set | 6.274 GiB prior profile | **384.2 MiB** |
| Retained PSF preparation | None | **166.00 MiB** within 256 MiB |

Cold range: 23.671–24.079 s. The new measurements link the current, uninstrumented Release transform. The frozen reference reproduces the old checksum exactly; its timing scopes add a small overhead (see the earlier control measurements).

This is approximately **2.89x faster** than the earlier profile, or **2.70x** against the matched one-run reference. Kernel count falls by **98.05%**. Do not attribute the entire speedup to threading: coarser keys remove most kernel fits and greatly reduce working-set pressure.

Two reused eight-iteration runs take 23.470 and 23.405 s (median 23.438 s), with one preparation build and cache hits incrementing to two. Output is pixelwise identical to the cold build. After these changes, convolution dominates; reuse removes preparation but does not accelerate the unchanged H/HT loops.

## Approximation quality

Compared every output channel value against the frozen pre-optimization 0.001-step reference:

- RMSE: **116.16** native 16-bit units; MAE: 78.61.
- Full-scale PSNR: **55.03 dB** (65535 full scale).
- Median absolute difference: 50; 95th percentile: 250; 99th percentile: 379; 99.9th percentile: 585.
- Maximum absolute difference: **3725** units. Coarser quantization is an approximation; these results do not establish identical appearance or accuracy on other datasets.
- Per-channel mean shifts: 0.282, 0.234, 0.202 units.

Kernel covariance tests exercise coarse-cache collisions across widths, motion lengths and rotations, with unit mass, nonnegative weights, zero centroid and component error within the configured budget. Exact kernel fitting and parameter precision remain unchanged.

## Validation

- 24 DeconvTransform tests and 14 Registrator tests pass.
- Six GUI integration tests pass, including new-setting save/load and legacy preset migration.
- Added exact fresh/reused output checks, modified-input/detection-setting invalidation, serial/parallel pixel equality, LRU eviction, retained-byte limits and failure before oversized-field kernel allocation.
- Debug GUI and Debug/Release core builds succeed.

## Artifacts

- `optimized-m22-full-cold.csv`: three cache-cleared measurements.
- `optimized-m22-full-reuse.csv`: one preparation build followed by two measured reuse hits.
- `reference-m22-full.csv`: matched frozen reference; checksum agrees with the original profile.
- `optimization-quality.json`, `optimization-summary.json`: exact metrics, runs, cache statistics and current source hashes.
- `reference-m22-full.raw`, `optimized-m22-full.raw`, `optimized-m22-full-reuse.raw`: native RGB48 outputs used for the pixelwise comparison.

The frozen reference and current performance harness are diagnostic artifacts under Tests/Profiling; they are not linked into the normal GUI or library builds.
