# DeconvTransform Release profiling

Measured on the current checkout after the signed moment-measurement fix and DeconvWindow addition. Production transform sources were not modified for profiling.

## Environment and method

- Intel Core i9-12900F: 16 physical cores, 24 logical processors; approximately 64 GiB RAM.
- Windows 11 Pro 10.0.26200; MSVC 14.44.35207, Visual Studio 2022, x64 Release.
- Primary profiles use `/Ox`, matching the core library. The harness links an instrumented copy of the current transform; other code comes from the Release library.
- One full warm-up followed by three measured runs, each in the same process. Each call rebuilds star detection, the PSF field and solver state, as `ApplyTransform` currently does.
- Image generation and TIFF decoding are outside timing. No GUI rendering, display resizing, disk output or GPU processing is included.
- Settings: 8 iterations, intensity 1, threshold 10%, minimum star size 5, maximum star size 40, fixed background 1000 in each native channel. The maximum-star-size/background values are explicit benchmark settings, not transform defaults.
- Synthetic images contain isolated unsaturated Gaussian stars on a constant background. The elliptical field has four stars with differing widths/orientations. Real data is the existing `Tests/TestFiles/TIFF/m22.tif` (1000 x 1000 RGB48).
- Reported times are phase wall times, not a CPU sampling profile. Nested phases must not be added twice: covariance fitting is inside kernel generation, which is inside PSF preparation; H/HT are inside the solver. Transpose totals include the normalization pass (9 calls for 8 iterations).
- Phase columns below use the run with median overall wall time. Peak working set is the maximum observed for that workload process, including warm-up, native image, libraries, allocator state and PSFs; it is not a precise live-allocation measurement.

## Measurements

| Workload | Pixels | Total (s) | PSF preparation (s) | Forward H (s) | Transpose HT (s) | Unique kernels | Peak working set (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single PSF, Gray16 | 1024 x 768 | 2.245 | 0.000 | 1.202 | 1.013 | 1 | 0.056 |
| Single PSF, RGB48 | 1024 x 768 | 3.448 | 0.000 | 2.127 | 1.240 | 1 | 0.151 |
| Varying elliptical PSFs, Gray16 | 512 x 384 | 3.031 | 1.406 | 0.874 | 0.716 | 71,599 | 0.281 |
| m22 top-left crop, RGB48 | 512 x 384 | 9.492 | 5.550 | 2.463 | 1.359 | 173,265 | 1.038 |
| m22 full native image, RGB48 | 1000 x 1000 | 68.408 | 40.673 | 16.824 | 8.946 | 757,854 | 6.274 |

Full-image repeat range: **65.537–68.931 s**. Median **68.408 s**. Of 396 detected stars, 159 survive PSF filtering. All 1,000,000 pixels receive a PSF; **757,854 distinct kernels** are stored, i.e. 75.8% as many kernels as pixels. The largest kernel is 49 x 49, and the pixel-weighted average kernel area is 920.3 taps.

Full-image breakdown from the median run:

| Phase | Seconds | Share of total |
|---|---:|---:|
| PSF preparation | 40.673 | 59.5% |
| Forward H, 8 calls | 16.824 | 24.6% |
| Transpose HT, 9 calls | 8.946 | 13.1% |
| Ratio + estimate updates | 0.060 | 0.09% |
| Other work, including setup and teardown | 1.905 | 2.8% |

Within preparation, kernel generation takes 40.061 s, including **26.622 s fitting discrete covariance**. The remaining kernel-generation work includes continuous-model sampling, normalization and temporary allocations. Star detection takes just 0.0107 s; triangulation and rasterization together take 0.0088 s.

The median run consumes 67.969 CPU-seconds over 68.408 wall-seconds, or approximately 0.99 effective cores. The dominant work is therefore effectively single-threaded despite the 24 logical processors. This does not prove whether individual loops are compute- or bandwidth-limited.

## Profiling overhead and output checks

The baseline executable links the unmodified production Release implementation, with no timing scopes in the transform:

| Control | Production Release median (s) | Instrumented median (s) | Difference |
|---|---:|---:|---:|
| Single PSF, Gray16 | 2.149 | 2.245 | +4.5% |
| m22 crop, RGB48 | 9.350 | 9.492 | +1.5% |

These differences include instrumentation/code-generation effects and machine variability; they are not a precise correction factor for the full-image timing. Sparse deterministic output checksums agree between the production and instrumented implementations for both controls. Every repeated full-image run also produces the same checksum. Checksums are a reproducibility check, not a replacement for pixelwise correctness tests.

## Optimization priorities supported by these measurements

1. **Address PSF preparation and storage for varying blur.** The fine covariance cache creates nearly one full double-precision kernel per pixel in the real image. This dominates time and memory. Collect cache representatives deterministically, then generate independent missing kernels in parallel. Any reduction in representative count or change of kernel representation should retain the existing covariance error budget and be checked for image-quality changes.
2. **Reuse preparation when only solver settings change.** Iterations, intensity and fixed solver background do not alter the detected PSF field. Reuse keyed by source-frame generation and star-detection settings can avoid repeating preparation during GUI adjustment. It needs an explicit memory budget: retaining this full field costs gigabytes.
3. **Parallelize H/HT next, especially for a single PSF.** In the uniform workload they account for almost all elapsed time. HT can use independent output rows; H needs output-owned tiles/halos to avoid scatter-write races and must retain each source pixel's PSF. Preserve the adjoint relation and edge normalization.
4. **Reduce buffers and fuse scalar passes for memory efficiency.** They remain useful improvements, but ratio/update work is less than 0.1% of the real full-image time. They are not the first speed bottleneck. PSF weights, rather than the seven solver buffers, account for most of the large varying-field working set.
5. **Do not prioritize triangulation or bitmap conversion.** Their measured costs are tiny compared with kernel generation and convolution.

The initial synthetic varying-width workload detected four stars but retained only two, so the implementation used its global-PSF fallback. It is excluded from the main varying-field comparison; `varying-diagnostic.csv` records this check. The four-star elliptical workload retains all four stars and exercises the actual varying-PSF path.

## Reproduction and artifacts

- `environment.json`: hardware, settings and SHA-256 hashes of the exact production sources.
- `summary.json`: per-run wall/CPU times, phase timings, cache cardinality and peak working sets.
- `*.csv`: raw logs, including warm-up lines. Older `/O2` pilot logs (`single-512-gray`, `wide-1024-rgb`, `varying-1024-gray`) are retained for audit but are not used in the primary table.
- `DeconvProfileImpl.cpp`: isolated instrumented snapshot; production source files are untouched.
- `DeconvProfile.cpp`, `DeconvProfile.h`, `DeconvProfile.targets`: harness and build definition. The snapshot records local include paths and must be regenerated when moving the checkout or profiling a different implementation.

Build from the repository root in PowerShell (with the same third-party runtime DLL search paths as acmb-gui):

```powershell
msbuild AstroCombiner.vcxproj /p:Configuration=Release /p:Platform=x64
$targets = (Resolve-Path Tests/Profiling/DeconvProfile.targets).Path
msbuild Tests/acmb-tests.vcxproj /p:Configuration=Release /p:Platform=x64 /p:ForceImportAfterCppTargets="$targets"
Tests/x64/Release/deconv-profile.exe real 1000 1000 rgb 8 3
# Uninstrumented control:
msbuild Tests/acmb-tests.vcxproj /p:Configuration=Release /p:Platform=x64 /p:ProfileBaseline=true /p:ForceImportAfterCppTargets="$targets"
Tests/x64/Release/deconv-profile-baseline.exe real 512 384 rgb 8 3
python Tests/Profiling/summarize.py
```

No speed optimizations were applied as part of this profiling task. The five primary profiles cover small synthetic workloads and one real 1 MP image; they do not establish timings for large 24 MP frames, other hardware, other iteration counts or other PSF distributions.
