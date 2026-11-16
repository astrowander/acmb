# Current parallel DeconvTransform: phase timings

## Method

Current production transform and operator sources are unchanged from PARALLEL_RESULTS.md (verified by SHA-256). A separate instrumented copy wraps coarse phases around TBB calls. Timing counters use relaxed atomics; there is no per-tap or per-worker fitting instrumentation. Parallel elapsed time is measured at the calling thread, so worker durations are not incorrectly summed into wall time.

Environment: i9-12900F (16 physical / 24 logical processors), Windows 11 Pro, MSVC 14.44.35207, x64 Release. Compiler logs were checked and the final profiling build matches production optimization flags: `/Ox /Oi /Ot /GL /Gy /fp:precise`, `NDEBUG`, conformance and SDL checks. Initial mismatched-flag pilot data is retained under `pilot-*` and excluded from the tables.

One warm-up followed by seven measured runs per workload. Cold runs clear the prepared-field cache before each call, outside timing; reused runs build during warm-up and hit the cache in every measured call. Input generation/decoding and output dumps are excluded. Settings: eight iterations, intensity 1, threshold 10%, star sizes 5–40, background 1000 per channel, covariance step 0.5 pixel^2 and 256 MiB reuse budget.

Full-image workload: native 1000 x 1000 RGB48 m22.tif. The field contains 14,807 kernels and retains about 166 MiB.

## Full-image phase breakdown

Columns use the sample with median total wall time, preserving an additive breakdown. The transpose row excludes its separately listed initial normalization pass. Setup includes input conversion; do not add the nested input-conversion log again.

| Phase | Cold ms | Cold share | Reused ms | Reused share |
|---|---:|---:|---:|---:|
| Preparation | 236.8 | 12.5% | 2.2 | 0.1% |
| Forward H (8 passes) | 875.2 | 46.2% | 868.8 | 53.0% |
| Transpose HT corrections (8 passes) | 580.4 | 30.6% | 581.0 | 35.4% |
| Normalization HT (1 pass) | 74.5 | 3.9% | 66.5 | 4.1% |
| Ratio (8 passes) | 37.3 | 2.0% | 35.6 | 2.2% |
| Estimate update (8 passes) | 42.9 | 2.3% | 40.4 | 2.5% |
| Solver setup, including input conversion | 28.2 | 1.5% | 24.7 | 1.5% |
| Output conversion | 8.1 | 0.4% | 8.1 | 0.5% |
| Final blend | 5.2 | 0.3% | 5.1 | 0.3% |
| Other, including profiling metadata and teardown | 7.1 | 0.4% | 6.7 | 0.4% |
| **Total** | **1895.7** | **100%** | **1639.2** | **100%** |

Cold range: 1859.8–2036.8 ms. Reused range: 1628.1–1715.4 ms.

Convolution including normalization accounts for **80.7% cold** and **92.5% reused**. Preparation is no longer the dominant cost.

Cold preparation details (nested within the preparation row):

- PSF cache planning + generation: 210.3 ms.
- Parallel kernel generation: 112.8 ms, included above; remaining planning/bookkeeping: 97.4 ms.
- Star detection: 11.7 ms; triangulation/rasterization: 8.7 ms.
- Source clone: 2.24 ms; grayscale conversion: 0.88 ms; storing preparation: 1.83 ms.
- On reuse, source-byte validation/lookup takes 0.45 ms, and preparation including the source clone takes 2.22 ms.

## Uniform-PSF controls

1024 x 768 synthetic images, same eight iterations:

| Format | Total ms | Forward H ms | HT corrections ms | Normalization ms | Ratio + update ms | Ratio + update share |
|---|---:|---:|---:|---:|---:|---:|
| Gray16 | 167.4 | 68.3 | 53.7 | 7.5 | 21.0 | 12.5% |
| RGB48 | 351.1 | 149.3 | 92.0 | 12.3 | 56.0 | 15.9% |

The scalar passes are more significant when kernels are small: roughly 13–16% here, versus approximately 4–5% for the real varying-PSF image.

## Controls, variability and correctness

The uninstrumented executable links the actual production Release library:

| Batch | Median ms | Range ms |
|---|---:|---:|
| Cold control | 1401.8 | 1366.8–1667.5 |
| Reused control | 1667.3 | 1640.5–1863.6 |
| Additional cold control before paired pilot | 1405.4 | 1385.8–1435.7 |
| Additional cold control after paired pilot | 1861.6 | 1837.7–1872.7 |

There is substantial runtime drift even in unmodified production controls. A bracketing diagnostic batch showed production cold times moving from around 1.4 s to around 1.86 s, with instrumented samples overlapping both ranges. The cause was not measured. These tables therefore describe the instrumented phase distribution, not a precise instrumentation-overhead correction or a regression from the earlier 1.40 s result. Small differences between separate batches should not be treated as optimization gains.

All four full-image output dumps (instrumented/control, cold/reused) match the saved pre-profiling result **pixel for pixel across all 3,000,000 channel values**. No production sources were changed. Output validation is in phases-quality.json; source hashes and every sample are in phases-summary.json.

## What to optimize next

1. **Convolution remains the main target.** Tile/grain-size tuning and SIMD/data-access experiments have the largest remaining time budget. Changes should retain scalar equivalence and the adjoint tests.
2. **Direct normalization is a useful small improvement.** Replacing HT(ones) targets about 4% of the full-image runtime; even eliminating that pass entirely cannot produce a large end-to-end speedup by itself. A cached full-kernel mass can handle interior pixels, with clipped sums at edges.
3. **Buffer fusion is useful primarily for memory, with modest wall-time savings.** Updating estimates during HT targets the separate update pass; reusing predicted as ratio removes a full RGB double buffer. Direct normalization plus eliminating the update pass has a theoretical ceiling of roughly 7% speedup on the reused m22 case, assuming both costs disappeared completely. Actual gains would be lower.
4. **Scalar pass parallelism/fusion matters more for uniform, small PSFs.** Ratio plus updates occupy about 13–16% of those controls, so they deserve attention alongside normalization.
5. **Do not prioritize prepared-cache lookup, bitmap conversion or further coarse quantization.** Lookup is under a millisecond here, conversion is a small fraction, and changing quantization would introduce another quality tradeoff for a preparation cost already absent on reuse.

No optimization was applied during this task. CurrentDeconvProfileImpl.cpp is an isolated diagnostic snapshot. Raw final logs are phases-m22-cold.csv, phases-m22-reuse.csv, phases-single-gray.csv and phases-single-rgb.csv; phase timing includes dispatch/barrier and allocation costs inside each operation.
