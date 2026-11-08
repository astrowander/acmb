#pragma once
// Internal PSF model shared by DeconvTransform and its numerical regression tests.
#include "../Core/bitmap.h"
#include "../Registrator/star.h"
#include <cmath>
#include <cstring>
#include <optional>
#include <cstdint>
#include <functional>

ACMB_NAMESPACE_BEGIN

struct StarMoments
{
    double theta;
    double L;
    double sigma;

    auto operator<=>(const StarMoments& rhs) const = default;
};

// Cache approximation is separate from model estimation. Two covariances sharing
// a key differ by at most this amount in each component (in pixel^2).
inline constexpr double psfCacheCovarianceStep = 0.25;
struct PSFCacheKey
{
    int64_t xx;
    int64_t yy;
    int64_t xy;
    bool operator==(const PSFCacheKey&) const = default;
};
struct PSFCacheKeyHasher
{
    size_t operator()(const PSFCacheKey& key) const
    {
        return std::hash<int64_t>{}(key.xx) ^ (std::hash<int64_t>{}(key.yy) << 1)
             ^ (std::hash<int64_t>{}(key.xy) << 2);
    }
};
// Unrepresentable or nonfinite keys bypass cache reuse; they are never cast to integers.
std::optional<PSFCacheKey> CalculatePSFCacheKey(const Star::MomentMatrix& m, double step = psfCacheCovarianceStep);

struct PSFReuseCacheStats
{
    size_t bytes = 0; // Retained PSF fields and their source snapshots.
    size_t lastFieldBytes = 0;
    size_t rejectedBytes = 0; // Lower bound on the most recently rejected field.
    size_t limit = 0;
    size_t entries = 0;
    size_t hits = 0;
    size_t builds = 0;
    size_t kernels = 0;
};
// Diagnostics for tests/benchmarks. Clearing retained data does not invalidate active users.
PSFReuseCacheStats GetDeconvPSFReuseCacheStats();
void ClearDeconvPSFReuseCache();
// Reject oversized PSF allocations before allocating and record the required bytes.
void CheckDeconvPSFMemoryBudget(size_t bytes);

struct PSF
{
    int size = 0;
    std::vector<double> data;

    double& operator()(int y, int x)
    {
        return data[y * size + x];
    }

    double operator()(int y, int x) const
    {
        return data[y * size + x];
    }

    std::shared_ptr<Bitmap<PixelFormat::Gray16>> GetAsBitmap(const std::string& filename) const
    {
        std::vector<uint16_t> bitmapData(size * size);
        double maxValue = *std::max_element(data.begin(), data.end());
        for (int i = 0; i < size * size; ++i)
        {
            bitmapData[i] = static_cast<uint16_t>(std::round((data[i] / maxValue) * 65535.0));
        }
        auto pBitmap = IBitmap::Create(size, size, PixelFormat::Gray16);
        for (int y = 0; y < size; ++y)
        {
            memcpy(pBitmap->GetPlanarScanline(y), &bitmapData[y * size], size * sizeof(uint16_t));
        }

        return std::static_pointer_cast<Bitmap<PixelFormat::Gray16>>(pBitmap);
    }
};


// Reject nonfinite and non-positive-definite covariance matrices.
std::optional<StarMoments> CalculateStarMoments(const Star::MomentMatrix& m);
// Throws invalid_argument for invalid parameters and length_error for oversized kernels.
int CalcKernelSize(double sigma, double L);
// Fits nonnegative discrete weights to unit mass, zero centroid and model covariance.
// Throws domain_error if the supplied support cannot be matched by the fit.
PSF MakePSF(int size, double L, double sigma, double theta);
// Gaussian model with the same principal variances as the measured moments.
// L retains the decomposition encoding: major variance = sigma^2 + L^2/12.
int CalcEllipticalKernelSize(const StarMoments& moments);
PSF MakeEllipticalPSF(int size, const StarMoments& moments);
// Remove the achievable circular target variance, retaining a sampled correction
// sigma of at least 0.5 px (or the measured minor sigma if already narrower).
StarMoments CalculateCorrectionMoments(const StarMoments& observed, double targetSigma);

ACMB_NAMESPACE_END
