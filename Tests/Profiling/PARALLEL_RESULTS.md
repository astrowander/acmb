# Parallel H / HT results

## Implementation

- `ApplyHT` gathers into independent output rows using TBB blocked ranges.
- `ApplyH` uses output-owned 128 x 32 tiles. Each tile visits contributing source pixels inside a halo determined by the largest actual kernel. Kernel ranges are intersected with the tile once per source pixel; the inner tap loop has no bounds branch.
- The forward operator always uses the **source pixel's PSF**, preserving the spatially varying model. The transpose uses the matching weights and the same image-edge clipping.
- Each output pixel has one writer. No atomics, shared-write reductions or per-thread full-image accumulation buffers are needed.
- Source contributions retain their original raster order, and transpose taps retain their original kernel order. This preserves numerical results independently of scheduling.
- The implementation is in the internal `Transforms/DeconvOperators.h`, shared by production and numerical tests.

## Release measurements

Same i9-12900F, 16 physical / 24 logical processors, MSVC x64 Release environment and full native 1000 x 1000 RGB48 m22 image. Eight iterations; covariance step 0.5 pixel^2; 256 MiB cache limit; other settings match OPTIMIZATION_RESULTS.md. No production timing instrumentation is used. Input decoding and output dumping are excluded.

| Mode | Before parallel operators | After | Speedup |
|---|---:|---:|---:|
| Cold preparation, median of 3 runs | 23.692 s | **1.399 s** | **16.93x** |
| Reused prepared PSFs, median of 2 cache-hit runs | 23.438 s | **1.195 s** | **19.62x** |

New cold range: 1.394–1.443 s. Reused times: 1.182, 1.207 s.

Limiting TBB to one worker takes **13.014 s** (one sample). This also serializes PSF generation, so it is a whole-transform control, not an isolated operator scaling measurement. The improvement over the previous serial implementation also includes clipped tap ranges and pointer-based access, not just worker parallelism.

Peak working set remains approximately **384.0 MiB**. The prepared field still has 14,807 kernels and retains about 166.00 MiB; no new approximation or quantization change was introduced.

## Correctness

Full pixelwise comparison of all **3,000,000 channel values** against the saved pre-parallel 0.5-step result:

| Output | Different values | Maximum absolute difference |
|---|---:|---:|
| parallel-m22-full.raw | 0 | 0 |
| parallel-m22-reuse.raw | 0 | 0 |
| parallel-m22-one-thread.raw | 0 | 0 |

This verifies equality to the immediately preceding implementation. It does not undo the earlier approximation from changing quantization from 0.001 to 0.5; that tradeoff remains documented in OPTIMIZATION_RESULTS.md.

Validation:

- 27 DeconvTransform + 14 Registrator tests pass in **both Debug and Release**.
- Six GUI integration tests pass; Debug GUI build succeeds.
- Direct operator tests cover scalar scatter/gather equivalence, the adjoint identity, an explicit dense-matrix oracle, varying and asymmetric kernels, missing PSFs, one-pixel images, partial tiles, and kernels larger than tiles/image dimensions.
- Restoration matches exactly between one worker and normal parallel execution in Gray8, Gray16, RGB24 and RGB48.

Raw timings are in `parallel-m22-full-cold.csv`, `parallel-m22-full-reuse.csv`, and `parallel-m22-one-thread.csv`. Pixelwise results and source hashes are in `parallel-quality.json` and `parallel-summary.json`.

These are measurements for this image and machine, not a guaranteed speedup for all image sizes, hardware or PSF fields.
