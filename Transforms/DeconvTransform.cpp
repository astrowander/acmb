#include "DeconvTransform.h"
#include "DeconvPSF.h"
#include "DeconvOperators.h"
#include "converter.h"
#include "../Registrator/registrator.h"
#include "../Geometry/delaunator.hpp"
#include "../Geometry/triangle.h"

#include <optional>
#include <algorithm>
#include <unordered_map>
#include <list>
#include <mutex>
#include <tbb/parallel_for.h>


ACMB_NAMESPACE_BEGIN

static constexpr double epsilon = 1e-6;

std::optional<PSFCacheKey> CalculatePSFCacheKey(const Star::MomentMatrix& m, double step)
{
    if (!std::isfinite(step) || step <= 0.0)
        return std::nullopt;
    const auto quantize = [step](double value) -> std::optional<int64_t>
    {
        const double bin = std::round(value / step);
        // A strict limit also avoids double's rounded-up representation of INT64_MAX.
        if (!std::isfinite(bin) || std::abs(bin) >= double(std::numeric_limits<int64_t>::max()))
            return std::nullopt;
        return static_cast<int64_t>(bin);
    };
    const auto xx = quantize(m.xx), yy = quantize(m.yy), xy = quantize(m.xy);
    if (!xx || !yy || !xy)
        return std::nullopt;
    return PSFCacheKey{*xx, *yy, *xy};
}

std::optional<StarMoments> CalculateStarMoments(const Star::MomentMatrix& m)
{
    if (!std::isfinite(m.xx) || !std::isfinite(m.yy) || !std::isfinite(m.xy)
        || m.xx <= 0.0 || m.yy <= 0.0)
        return std::nullopt;

    // Scale before checking positive definiteness or decomposing to avoid overflow.
    const double scale = std::max(m.xx, m.yy);
    const double xx = m.xx / scale;
    const double yy = m.yy / scale;
    const double xy = m.xy / scale;
    if (!std::isfinite(xy) || std::abs(xy) >= 1.0)
        return std::nullopt;
    const double determinant = std::fma(xx, yy, -xy * xy);
    if (!(determinant > 0.0))
        return std::nullopt;

    const double d = std::hypot(xx - yy, 2.0 * xy);
    const double lambdaMax = (xx + yy + d) / 2.0;
    // det / lambdaMax avoids cancellation in (trace - discriminant) / 2.
    const double lambdaMin = determinant / lambdaMax;
    if (!std::isfinite(lambdaMax) || !std::isfinite(lambdaMin)
        || lambdaMin <= 0.0 || lambdaMax <= 0.0)
        return std::nullopt;

    const double rootScale = std::sqrt(scale);
    StarMoments res { .theta = 0.5 * std::atan2(2.0 * xy, xx - yy),
                      .L = std::sqrt(12.0 * std::max(0.0, lambdaMax - lambdaMin)) * rootScale,
                      .sigma = std::sqrt(lambdaMin) * rootScale };
    if (!std::isfinite(res.theta) || !std::isfinite(res.L) || !std::isfinite(res.sigma))
        return std::nullopt;

    return res;
}

int CalcKernelSize(double sigma, double L)
{
    if (!std::isfinite(sigma) || !std::isfinite(L) || sigma < 0.0 || L < 0.0)
        throw std::invalid_argument("PSF: kernel parameters must be finite and nonnegative");

    const double radius = std::ceil(0.5 * L + 4.0 * sigma);
    // PSF allocation and indexing currently use signed int products (size * size).
    const int maxSize = static_cast<int>(std::sqrt(double(std::numeric_limits<int>::max())));
    const int maxRadius = (maxSize - 1) / 2;
    if (!std::isfinite(radius) || radius > maxRadius)
        throw std::length_error("PSF: kernel size exceeds index range");
    return 2 * static_cast<int>(radius) + 1;
}

int calcMotionBlurKernelSize(double L)
{
    int radius =
        static_cast<int>(std::ceil(0.5 * L)) + 1;

    return 2 * radius + 1;
}

static std::vector<Star> FindStars(std::shared_ptr<IBitmap> pBitmap, double thresholdPercents, int minStarSize, int maxStarSize)
{
    Registrator registrator(thresholdPercents, minStarSize, maxStarSize);
    registrator.Registrate(pBitmap);
    std::vector<Star> stars;
    for (const auto& tileStars : registrator.GetStars())
    {
        stars.insert(stars.end(), tileStars.begin(), tileStars.end());
    }
    return stars;
}

static void FilterClippedStars(std::vector<Star>& stars, int width, int height)
{
    // Remove clipped stars
    std::erase_if(stars, [](const Star& star)
    {
        if ( star.isClipped )
            return true;

        return false;
    });

    // Remove stars that are too close to the image borders
    std::erase_if(stars, [width, height](const Star& star)
    {
        if ( star.rect.x <= 0 || star.rect.y <= 0 || star.rect.x + star.rect.width >= int(width) || star.rect.y + star.rect.height >= int(height) )
            return true;
        return false;
    });
}

static void FilterStarsWithInvalidMoments(std::vector<Star>& stars, std::unordered_map<PointD, std::pair<Star, StarMoments>, PointDHasher>& starMomentsMap)
{
    // Remove stars with invalid moments
    std::erase_if(stars, [&starMomentsMap](const Star& star)
    {
        auto moments = CalculateStarMoments(star.m);
        if ( moments.has_value() )
        {
            starMomentsMap[star.center.Rounded(epsilon)] = std::make_pair(star, moments.value());
            return false;
        }
        return true;
    });
}

static void FilterStarsTooFarFromMedian(std::vector<Star>& stars, std::unordered_map<PointD, std::pair<Star, StarMoments>, PointDHasher>& starMomentsMap)
{
    if (stars.empty())
        return;

    // find median L and sigma
    std::vector<double> LValues;
    std::vector<double> sigmaValues;
    for (const auto& star : stars)
    {
        const auto& moments = starMomentsMap[star.center.Rounded(epsilon)];
        LValues.push_back(moments.second.L);
        sigmaValues.push_back(moments.second.sigma);
    }
    std::sort(LValues.begin(), LValues.end());
    std::sort(sigmaValues.begin(), sigmaValues.end());
    const double medianL = LValues[LValues.size() / 2];
    const double medianSigma = sigmaValues[sigmaValues.size() / 2];
    // Remove stars that are too far from the median L and sigma
    std::erase_if(stars, [medianL, medianSigma, &starMomentsMap](const Star& star)
    {
        auto it = starMomentsMap.find(star.center.Rounded(epsilon));
        if ( it != starMomentsMap.end() && (std::abs(it->second.second.L - medianL) > 0.5 * medianL || std::abs(it->second.second.sigma - medianSigma) > 0.5 * medianSigma) )
        {
            starMomentsMap.erase(it);
            return true;
        }
        return false;
    });
}

static void TriangulateStars(const std::vector<Star>& stars, std::vector<Triangle>& triangles, std::vector<PointD>& hullPoints)
{
    std::vector<double> coords;
    for (const auto& star : stars)
    {
        coords.push_back(star.center.x);
        coords.push_back(star.center.y);
    }
    delaunator::Delaunator d(coords);
    size_t e = d.hull_start;
    do
    {
        hullPoints.push_back(PointD{d.coords[2 * e], d.coords[2 * e + 1]});
        e = d.hull_next[e];
    } while ( e != d.hull_start );
    triangles.reserve(d.triangles.size() / 3);
    for (int i = 0; i < int(d.triangles.size()); i += 3)
    {
        triangles.push_back(Triangle{
            PointD{d.coords[2 * d.triangles[i]], d.coords[2 * d.triangles[i] + 1]},
            PointD{d.coords[2 * d.triangles[i + 1]], d.coords[2 * d.triangles[i + 1] + 1]},
            PointD{d.coords[2 * d.triangles[i + 2]], d.coords[2 * d.triangles[i + 2] + 1]}
        });
    }
}

static void RasterizeTriangles(const std::vector<Triangle>& triangles, int width, int height, std::vector<int>& triangleIndicesMap)
{
    triangleIndicesMap.resize(width * height, -1);
    for (int i = 0; i < int(triangles.size()); ++i)
    {
        const Triangle& tri = triangles[i];
        const auto bbox = tri.GetBoundingBox();
        for (int y = std::max(0, int(bbox.y)); y < std::min(int(height), int(bbox.y + bbox.height)); ++y)
        {
            for (int x = std::max(0, int(bbox.x)); x < std::min(int(width), int(bbox.x + bbox.width)); ++x)
            {
                if (tri.IsPointInsideUnchecked(PointD{double(x + 0.5), double(y + 0.5)}))
                {
                    triangleIndicesMap[y * width + x] = i;
                }
            }
        }
    }
}

struct ProjectionToHullResult
{
    PointD p1;
    PointD p2;
    double param;
};

static ProjectionToHullResult ProjectPointToHull(const PointD& point, const std::vector<PointD>& hullPoints)
{
    double nearestEdgeDistSq = std::numeric_limits<double>::max();
    double nearestParam = 0.0;
    PointD nearestP1;
    PointD nearestP2;
    for (int i = 0; i < int(hullPoints.size()); ++i)
    {
        const PointD& p1 = hullPoints[i];
        const PointD& p2 = hullPoints[(i + 1) % hullPoints.size()];
        auto projectionResult = PointD::ProjectPointOntoSegment(point, p1, p2);
        if (projectionResult.distanceSq < nearestEdgeDistSq)
        {
            nearestEdgeDistSq = projectionResult.distanceSq;
            nearestParam = projectionResult.param;
            nearestP1 = p1;
            nearestP2 = p2;
        }
    }
    return {nearestP1, nearestP2, nearestParam};
}

static Star::MomentMatrix InterpolateMoments(const Star::MomentMatrix& m1, const Star::MomentMatrix& m2, double param)
{
    Star::MomentMatrix m;
    m.xx = (1 - param) * m1.xx + param * m2.xx;
    m.yy = (1 - param) * m1.yy + param * m2.yy;
    m.xy = (1 - param) * m1.xy + param * m2.xy;
    return m;
}

static Star::MomentMatrix InterpolateMoments(const Star::MomentMatrix& m1, const Star::MomentMatrix& m2, const Star::MomentMatrix& m3,
                                          std::array<double, 3> baryCoords)
{
    return Star::MomentMatrix
    {
        .xx = baryCoords[0] * m1.xx + baryCoords[1] * m2.xx + baryCoords[2] * m3.xx,
        .yy = baryCoords[0] * m1.yy + baryCoords[1] * m2.yy + baryCoords[2] * m3.yy,
        .xy = baryCoords[0] * m1.xy + baryCoords[1] * m2.xy + baryCoords[2] * m3.xy
    };
}


// Project the sampled model onto the requested discrete second moments by an
// exponential tilt. This minimizes relative entropy to the sampled PSF while
// keeping every weight nonnegative. Inversion symmetry fixes the centroid at zero.
static void MatchDiscreteCovariance(PSF& psf, const Star::MomentMatrix& target)
{
    using Vector = std::array<double, 3>;
    using Matrix = std::array<Vector, 3>;
    const double radius = psf.size / 2;
    if (target.xx > radius * radius || target.yy > radius * radius)
        throw std::domain_error("PSF: covariance exceeds kernel support");

    const Vector scales{std::max(1.0, target.xx), std::max(1.0, target.yy),
                        std::sqrt(std::max(1.0, target.xx)) * std::sqrt(std::max(1.0, target.yy))};
    const Vector desired{target.xx / scales[0], target.yy / scales[1], target.xy / scales[2]};
    std::vector<Vector> features(psf.data.size());
    std::vector<double> logBase(psf.data.size());
    for (int y = 0; y < psf.size; ++y)
        for (int x = 0; x < psf.size; ++x)
        {
            const size_t i = size_t(y) * psf.size + x;
            const double dx = x - radius, dy = y - radius;
            features[i] = {dx * dx / scales[0], dy * dy / scales[1], dx * dy / scales[2]};
            // A tiny positive seed makes underflowed samples available to the fit.
            // Pairing mirrored samples enforces inversion symmetry even after rounding.
            const double weight = 0.5 * psf.data[i] + 0.5 * psf.data[psf.data.size() - 1 - i];
            logBase[i] = std::log(std::max(weight, 1e-12 / psf.data.size()));
        }
    const auto dot = [](const Vector& a, const Vector& b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    struct Evaluation
    {
        double objective;
        Vector mean{};
        Matrix hessian{};
    };
    const auto evaluate = [&](const Vector& coefficients, std::vector<double>& weights)
    {
        double peak = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < weights.size(); ++i)
        {
            weights[i] = logBase[i] + dot(coefficients, features[i]);
            peak = std::max(peak, weights[i]);
        }
        double sum = 0.0;
        for (double& weight : weights)
        {
            weight = std::exp(weight - peak);
            sum += weight;
        }
        Evaluation result{peak + std::log(sum) - dot(coefficients, desired)};
        for (size_t i = 0; i < weights.size(); ++i)
        {
            weights[i] /= sum;
            for (size_t j = 0; j < 3; ++j)
                result.mean[j] += weights[i] * features[i][j];
        }
        for (size_t i = 0; i < weights.size(); ++i)
            for (size_t j = 0; j < 3; ++j)
                for (size_t k = 0; k < 3; ++k)
                    result.hessian[j][k] += weights[i] * (features[i][j] - result.mean[j])
                                                                  * (features[i][k] - result.mean[k]);
        return result;
    };

    Vector coefficients{};
    std::vector<double> weights(psf.data.size()), candidateWeights(psf.data.size());
    auto current = evaluate(coefficients, weights);
    for (int iteration = 0; iteration < 160; ++iteration)
    {
        Vector gradient{};
        double error = 0.0;
        for (size_t j = 0; j < 3; ++j)
        {
            gradient[j] = current.mean[j] - desired[j];
            error = std::max(error, std::abs(gradient[j]));
        }
        if (error <= 1e-10)
        {
            psf.data = std::move(weights);
            return;
        }

        // Damped Newton solve, with pivoting for almost singular narrow kernels.
        Matrix hessian = current.hessian;
        Vector direction = gradient;
        for (size_t j = 0; j < 3; ++j)
            hessian[j][j] += 1e-12;
        for (size_t j = 0; j < 3; ++j)
        {
            size_t pivot = j;
            for (size_t k = j + 1; k < 3; ++k)
                if (std::abs(hessian[k][j]) > std::abs(hessian[pivot][j]))
                    pivot = k;
            std::swap(hessian[j], hessian[pivot]);
            std::swap(direction[j], direction[pivot]);
            const double diagonal = hessian[j][j];
            for (size_t k = j; k < 3; ++k)
                hessian[j][k] /= diagonal;
            direction[j] /= diagonal;
            for (size_t row = 0; row < 3; ++row)
            {
                if (row == j)
                    continue;
                const double factor = hessian[row][j];
                for (size_t k = j; k < 3; ++k)
                    hessian[row][k] -= factor * hessian[j][k];
                direction[row] -= factor * direction[j];
            }
        }
        double maxChange = 0.0;
        for (const auto& feature : features)
            maxChange = std::max(maxChange, std::abs(dot(direction, feature)));
        if (!std::isfinite(maxChange))
            break;
        if (maxChange > 20.0)
            for (double& value : direction)
                value *= 20.0 / maxChange;
        bool accepted = false;
        double step = 1.0;
        for (int trial = 0; trial < 40; ++trial, step *= 0.5)
        {
            Vector candidate;
            for (size_t j = 0; j < 3; ++j)
                candidate[j] = coefficients[j] - step * direction[j];
            const auto next = evaluate(candidate, candidateWeights);
            if (std::isfinite(next.objective)
                && next.objective <= current.objective - 1e-4 * step * dot(gradient, direction) + 1e-14)
            {
                coefficients = candidate;
                current = next;
                weights.swap(candidateWeights);
                accepted = true;
                break;
            }
        }
        if (!accepted)
            break;
    }
    // Some thin rotated covariances cannot be represented on the supplied lattice.
    // Never silently return a kernel with the wrong moments or negative weights.
    throw std::domain_error("PSF: unable to match covariance on kernel support");
}

PSF MakePSF(int size, double L, double sigma, double theta)
{
    constexpr double PI = 3.14159265358979323846;
    constexpr double SQRT2 = 1.4142135623730950488;

    if (!std::isfinite(theta) || !std::isfinite(sigma) || sigma <= 0.0)
        throw std::invalid_argument("PSF: sigma must be positive and theta finite");
    CalcKernelSize(sigma, L); // Validate parameters and the supported index range.
    if (size <= 0 || size % 2 == 0)
        throw std::invalid_argument("PSF: kernel size must be positive and odd");
    if (size > std::sqrt(double(std::numeric_limits<int>::max())))
        throw std::length_error("PSF: kernel size exceeds index range");

    PSF psf;
    psf.size = size;
    psf.data.assign(size * size, 0.0);

    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    double sum = 0.0;
    const int halfSize = size / 2;

    for ( int ky = 0; ky < size; ++ky )
    {
        for ( int kx = 0; kx < size; ++kx )
        {
            const double x = kx - halfSize;
            const double y = ky - halfSize;

            const double u = x * ct + y * st;
            const double v = -x * st + y * ct;

            double value;

            if ( L < 1e-6 )
            {
                const double r2 = x * x + y * y;

                value =
                    std::exp(-r2 / (2.0 * sigma * sigma)) /
                    (2.0 * PI * sigma * sigma);
            }
            else
            {
                const double a =
                    (u + 0.5 * L) /
                    (SQRT2 * sigma);

                const double b =
                    (u - 0.5 * L) /
                    (SQRT2 * sigma);

                const double longitudinal =
                    std::erf(a) - std::erf(b);

                const double transverse =
                    std::exp(
                        -(v * v) /
                        (2.0 * sigma * sigma)
                    );

                value =
                    transverse * longitudinal /
                    (
                        2.0 *
                        L *
                        std::sqrt(2.0 * PI) *
                        sigma
                        );
            }

            psf(ky, kx) = value;
            sum += value;
        }
    }

    if ( sum > 0.0 )
    {
        for ( double& v : psf.data )
            v /= sum;
    }

    const double variance = sigma * sigma;
    const double motionVariance = (L / std::sqrt(12.0)) * (L / std::sqrt(12.0));
    MatchDiscreteCovariance(psf, {variance + motionVariance * ct * ct,
                                 variance + motionVariance * st * st,
                                 motionVariance * ct * st});
    return psf;
}

StarMoments CalculateCorrectionMoments(const StarMoments& observed, double targetSigma)
{
    if (!std::isfinite(targetSigma) || targetSigma < 0 || !std::isfinite(observed.sigma)
        || observed.sigma <= 0 || !std::isfinite(observed.L) || observed.L < 0 || !std::isfinite(observed.theta))
        throw std::invalid_argument("PSF correction: invalid moments or target width");
    const double minorVariance = observed.sigma * observed.sigma;
    // A singular rotated Gaussian generally cannot be represented by nonnegative
    // weights on the pixel lattice. Limit the target instead of creating an
    // invalid covariance or introducing an extra smoothing operation.
    const double floor = std::min(0.25, minorVariance);
    const double removed = std::min(targetSigma * targetSigma, std::max(0.0, minorVariance - floor));
    auto correction = observed;
    correction.sigma = std::sqrt(std::max(floor, minorVariance - removed));
    return correction;
}

int CalcEllipticalKernelSize(const StarMoments& moments)
{
    return CalcKernelSize(std::hypot(moments.sigma, moments.L / std::sqrt(12.0)), 0);
}

PSF MakeEllipticalPSF(int size, const StarMoments& moments)
{
    if (!std::isfinite(moments.theta) || !std::isfinite(moments.sigma) || moments.sigma <= 0
        || !std::isfinite(moments.L) || moments.L < 0)
        throw std::invalid_argument("Elliptical PSF: invalid moments");
    if (size <= 0 || size % 2 == 0 || size > std::sqrt(double(std::numeric_limits<int>::max())))
        throw std::invalid_argument("Elliptical PSF: invalid support");
    const double major = std::hypot(moments.sigma, moments.L / std::sqrt(12.0));
    const double c = std::cos(moments.theta), s = std::sin(moments.theta);
    PSF psf;
    psf.size = size;
    psf.data.resize(size_t(size) * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
        {
            const double dx = x - size / 2, dy = y - size / 2;
            const double u = (c * dx + s * dy) / major;
            const double v = (-s * dx + c * dy) / moments.sigma;
            psf(y, x) = std::exp(-0.5 * (u * u + v * v));
        }
    const double variance = moments.sigma * moments.sigma;
    const double excess = moments.L * moments.L / 12.0;
    MatchDiscreteCovariance(psf, {variance + excess * c * c, variance + excess * s * s, excess * c * s});
    return psf;
}

PSF MakeMotionPSF(int size, double L, double theta)
{
    L = std::max(L, 0.0);

    PSF psf;
    psf.size = size;
    psf.data.assign(size * size, 0.0);

    const int halfSize = size / 2;

    // Если смаза почти нет — delta kernel.
    if ( L < 1e-6 )
    {
        psf(halfSize, halfSize) = 1.0;
        return psf;
    }

    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    // Количество сэмплов вдоль линии.
    // 8 сэмплов на пиксель длины обычно хватает.
    const int samples = std::max(
        16,
        static_cast<int>(std::ceil(L * 8.0))
    );

    for ( int i = 0; i < samples; ++i )
    {

        const double t =
            L * (
                (static_cast<double>(i) + 0.5) /
                static_cast<double>(samples)
                - 0.5
                );

        // Координаты sample в системе kernel
        const double x =
            static_cast<double>(halfSize) + t * ct;

        const double y =
            static_cast<double>(halfSize) + t * st;

        const int x0 = static_cast<int>(std::floor(x));
        const int y0 = static_cast<int>(std::floor(y));

        const double fx = x - x0;
        const double fy = y - y0;

        auto Add = [&](int px, int py, double w)
        {
            if ( px >= 0 && px < size &&
                py >= 0 && py < size )
            {
                psf(py, px) += w;
            }
        };

        // Bilinear splatting
        Add(x0, y0, (1.0 - fx) * (1.0 - fy));
        Add(x0 + 1, y0, fx * (1.0 - fy));
        Add(x0, y0 + 1, (1.0 - fx) * fy);
        Add(x0 + 1, y0 + 1, fx * fy);
    }

    // Нормализация
    double sum = 0.0;
    for ( double v : psf.data )
        sum += v;

    if ( sum > 0.0 )
    {
        for ( double& v : psf.data )
            v /= sum;
    }

    return psf;
}

using PositionToStarAndMomentsMap = std::unordered_map <PointD, std::pair<Star, StarMoments>, PointDHasher>;

class PSFCache
{
    std::vector<PSF> _psfCache;
    std::vector<int> _psfIndices;
    size_t _memoryLimit;
    int _maxRadius = 0;
    
public:
    PSFCache(int width, int height, size_t memoryLimit)
        : _memoryLimit(memoryLimit)
    {
        CheckMemory(sizeof(*this) + size_t(width) * height * sizeof(int));
        _psfIndices.assign(size_t(width) * height, -1);
    }

    size_t KernelCount() const { return _psfCache.size(); }
    int GetMaxRadius() const { return _maxRadius; }

    size_t MemoryUsageBytes() const
    {
        size_t bytes = sizeof(*this) + _psfIndices.capacity() * sizeof(int) + _psfCache.capacity() * sizeof(PSF);
        for (const auto& psf : _psfCache)
            bytes += psf.data.capacity() * sizeof(double);
        return bytes;
    }

    void CheckMemory(size_t bytes) const
    {
        CheckDeconvPSFMemoryBudget(bytes);
    }

    const PSF& GetPSF(int px) const
    {
        int psfIdx = _psfIndices[px];
        if ( psfIdx == -1 )
        {
            static const PSF emptyPSF;
            return emptyPSF;
        }

        return _psfCache[psfIdx];
    }

    void Clear()
    {
        _psfCache.clear();
        _maxRadius = 0;
        std::fill(_psfIndices.begin(), _psfIndices.end(), -1);
    }

    void GenerateFromOneStar(const StarMoments& observed, int width, int height, double targetSigma)
    {
        Clear();
        const auto moments = CalculateCorrectionMoments(observed, targetSigma);
        const int size = CalcEllipticalKernelSize(moments);
        CheckMemory(MemoryUsageBytes() + sizeof(PSF) + size_t(size) * size * sizeof(double));
        _psfCache.push_back(MakeEllipticalPSF(size, moments));
        _maxRadius = size / 2;
        std::fill(_psfIndices.begin(), _psfIndices.end(), 0);
        CheckMemory(MemoryUsageBytes());
    }

    void Generate(const std::vector<Triangle>& triangles, const std::vector<PointD>& hullPoints, const std::vector<int>& triangleIndices, const PositionToStarAndMomentsMap& starMomentsMap, int width, int height, double step, double targetSigma)
    {
        Clear();
        struct Representative { StarMoments moments; int size; };
        std::vector<Representative> representatives;
        std::unordered_map<PSFCacheKey, int, PSFCacheKeyHasher> indices;
        size_t plannedBytes = sizeof(*this) + _psfIndices.capacity() * sizeof(int);


        for ( int y = 0; y < int(height); ++y )
        {
            for ( int x = 0; x < int(width); ++x )
            {
                Star::MomentMatrix m;

                int triIndex = triangleIndices[y * width + x];
                if ( triIndex == -1 )
                {
                    ProjectionToHullResult projection = ProjectPointToHull(PointD{ x + 0.5, y + 0.5 }, hullPoints);

                    // Interpolate moments from the two nearest hull points
                    auto it1 = starMomentsMap.find(projection.p1.Rounded(epsilon));
                    auto it2 = starMomentsMap.find(projection.p2.Rounded(epsilon));

                    if ( it1 != starMomentsMap.end() && it2 != starMomentsMap.end() )
                    {
                        m = InterpolateMoments(it1->second.first.m, it2->second.first.m, projection.param);
                    }
                }
                else
                {
                    const Triangle& tri = triangles[triIndex];
                    auto baryCoordsOpt = tri.GetBarycentricCoords(PointD{ x + 0.5, y + 0.5 });
                    if ( !baryCoordsOpt.has_value() )
                        continue;

                    auto it1 = starMomentsMap.find(tri.vertices[0].Rounded(epsilon));
                    auto it2 = starMomentsMap.find(tri.vertices[1].Rounded(epsilon));
                    auto it3 = starMomentsMap.find(tri.vertices[2].Rounded(epsilon));

                    if ( it1 == starMomentsMap.end() || it2 == starMomentsMap.end() || it3 == starMomentsMap.end() )
                        continue;

                    m = InterpolateMoments(
                        it1->second.first.m,
                        it2->second.first.m,
                        it3->second.first.m,
                        baryCoordsOpt.value()
                    );
                }

                std::optional<StarMoments> momentsOpt = CalculateStarMoments(m);
                if ( !momentsOpt.has_value() )
                    continue;

                const auto moments = CalculateCorrectionMoments(*momentsOpt, targetSigma);
                const double removed = momentsOpt->sigma * momentsOpt->sigma - moments.sigma * moments.sigma;
                const auto cacheKey = CalculatePSFCacheKey({m.xx - removed, m.yy - removed, m.xy}, step);
                auto psfIt = cacheKey ? indices.find(*cacheKey) : indices.end();
                int psfIdx = -1;

                if ( psfIt == indices.end() )
                {
                    const int size = CalcEllipticalKernelSize(moments);
                    const size_t bytes = sizeof(PSF) + size_t(size) * size * sizeof(double);
                    if (bytes > _memoryLimit - std::min(_memoryLimit, plannedBytes))
                        CheckMemory(plannedBytes + bytes);
                    plannedBytes += bytes;
                    psfIdx = static_cast<int>(representatives.size());
                    representatives.push_back({moments, size});
                    if (cacheKey)
                        indices.insert({*cacheKey, psfIdx});
                }
                else
                {
                    psfIdx = psfIt->second;
                }

                _psfIndices[y * width + x] = psfIdx;
            }
        }
        // Publish nothing until all independent kernels have completed. Raster-order
        // representatives above make results deterministic across worker counts.
        indices.clear();
        indices.rehash(0);
        _psfCache.resize(representatives.size());
        for (const auto& representative : representatives)
            _maxRadius = std::max(_maxRadius, representative.size / 2);
        tbb::parallel_for(size_t(0), representatives.size(), [&](size_t i)
        {
            const auto& representative = representatives[i];
            const auto& m = representative.moments;
            _psfCache[i] = MakeEllipticalPSF(representative.size, m);
        });
        CheckMemory(MemoryUsageBytes());
    }

};

namespace
{
struct PreparedPSFEntry
{
    uint32_t width, height;
    PixelFormat format;
    double threshold, step, targetSigma;
    int minStarSize, maxStarSize;
    std::vector<char> pixels;
    std::shared_ptr<const PSFCache> field;
    size_t bytes;
};
struct PreparedPSFPool
{
    std::mutex mutex;
    std::list<PreparedPSFEntry> entries;
    PSFReuseCacheStats stats;
    void Trim(size_t limit)
    {
        stats.limit = limit;
        while (stats.bytes > limit && !entries.empty())
        {
            stats.bytes -= entries.back().bytes;
            entries.pop_back();
        }
    }
};
PreparedPSFPool& PSFPool() { static PreparedPSFPool pool; return pool; }

bool MatchesPrepared(const PreparedPSFEntry& entry, IBitmapPtr source, const DeconvTransform::Settings& settings)
{
    return entry.width == source->GetWidth() && entry.height == source->GetHeight()
        && entry.format == source->GetPixelFormat() && entry.threshold == settings._thresholdPercents
        && entry.step == settings._psfCovarianceStep && entry.targetSigma == settings._targetSigma && entry.minStarSize == settings._minStarSize
        && entry.maxStarSize == settings._maxStarSize && entry.pixels.size() == source->GetByteSize()
        && std::memcmp(entry.pixels.data(), source->GetPlanarScanline(0), entry.pixels.size()) == 0;
}
std::shared_ptr<const PSFCache> FindPreparedPSFs(IBitmapPtr source, const DeconvTransform::Settings& settings, size_t limit)
{
    auto& pool = PSFPool();
    std::lock_guard lock(pool.mutex);
    pool.Trim(limit);
    for (auto it = pool.entries.begin(); it != pool.entries.end(); ++it)
        if (MatchesPrepared(*it, source, settings))
        {
            auto field = it->field;
            pool.entries.splice(pool.entries.begin(), pool.entries, it);
            pool.stats.lastFieldBytes = field->MemoryUsageBytes();
            pool.stats.rejectedBytes = 0;
            ++pool.stats.hits;
            return field;
        }
    return nullptr;
}
void StorePreparedPSFs(IBitmapPtr source, const DeconvTransform::Settings& settings,
    std::shared_ptr<const PSFCache> field, size_t limit)
{
    auto& pool = PSFPool();
    std::lock_guard lock(pool.mutex);
    pool.stats.lastFieldBytes = field->MemoryUsageBytes();
    pool.stats.rejectedBytes = 0;
    ++pool.stats.builds;
    pool.Trim(limit);
    const size_t bytes = sizeof(PreparedPSFEntry) + 2 * sizeof(void*) + field->MemoryUsageBytes() + source->GetByteSize();
    if (bytes > limit)
        return; // Field can be processed but its source snapshot will not fit the reuse budget.
    for (auto it = pool.entries.begin(); it != pool.entries.end(); ++it)
        if (MatchesPrepared(*it, source, settings))
            return; // A concurrent builder already published the same frame.
    while (!pool.entries.empty() && pool.stats.bytes > limit - bytes)
    {
        pool.stats.bytes -= pool.entries.back().bytes;
        pool.entries.pop_back();
    }
    const char* pixels = source->GetPlanarScanline(0);
    pool.entries.push_front({source->GetWidth(), source->GetHeight(), source->GetPixelFormat(),
        settings._thresholdPercents, settings._psfCovarianceStep, settings._targetSigma, settings._minStarSize, settings._maxStarSize,
        std::vector<char>(pixels, pixels + source->GetByteSize()), std::move(field), bytes});
    pool.stats.bytes += bytes;
}
}

void CheckDeconvPSFMemoryBudget(size_t bytes)
{
    if (bytes <= DeconvTransform::PSFMemoryLimitBytes) return;
    auto& pool = PSFPool();
    std::lock_guard lock(pool.mutex);
    pool.stats.rejectedBytes = bytes;
    throw std::length_error("Deconvolution PSFs exceed the 1 GiB memory cap; increase PSF tolerance");
}

PSFReuseCacheStats GetDeconvPSFReuseCacheStats()
{
    auto& pool = PSFPool();
    std::lock_guard lock(pool.mutex);
    auto stats = pool.stats;
    stats.entries = pool.entries.size();
    for (const auto& entry : pool.entries) stats.kernels += entry.field->KernelCount();
    return stats;
}
void ClearDeconvPSFReuseCache()
{
    auto& pool = PSFPool();
    std::lock_guard lock(pool.mutex);
    pool.entries.clear();
    pool.stats = {};
}

template<PixelFormat pixelFormat>
class DeconvTransformImpl : public DeconvTransform
{
    using ChannelType = typename PixelFormatTraits<pixelFormat>::ChannelType;
    static constexpr auto channelCount = PixelFormatTraits<pixelFormat>::channelCount;

    using FPImage = std::vector<double>;

    static FPImage ConvertBitmapToFPImage(std::shared_ptr<Bitmap<pixelFormat>> pBitmap)
    {
        const auto width = pBitmap->GetWidth();
        const auto height = pBitmap->GetHeight();
        FPImage image(width * height * channelCount);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                for (uint32_t c = 0; c < channelCount; ++c)
                {
                    image[(y * width + x) * channelCount + c] = double(pBitmap->GetChannel(x, y, c));
                }
            }
        }
        return image;
    }

    static std::shared_ptr<Bitmap<pixelFormat>> ConvertFPImageToBitmap(const FPImage& image, uint32_t width, uint32_t height, const std::array<double, channelCount>& bgValues)
    {
        auto pBitmap = std::make_shared<Bitmap<pixelFormat>>(width, height);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                for (uint32_t c = 0; c < channelCount; ++c)
                {
                    double value = image[(y * width + x) * channelCount + c] + bgValues[c] + 0.5;
                    value = std::clamp(value, 0.0, static_cast<double>(std::numeric_limits<ChannelType>::max()));
                    pBitmap->SetChannel(x, y, c, static_cast<ChannelType>(value));
                }
            }
        }
        return pBitmap;
    }

    static void ApplyH(const FPImage& input, FPImage& output, int width, int height, const PSFCache& cache)
    {
        detail::ApplyPSFForward<channelCount>(input, output, width, height, cache);
    }

    static void ApplyHT(const FPImage& input, FPImage& output, int width, int height, const PSFCache& cache)
    {
        detail::ApplyPSFTranspose<channelCount>(input, output, width, height, cache);
    }

    static std::shared_ptr<Bitmap<pixelFormat>> LucyRichardson(std::shared_ptr<Bitmap<pixelFormat>> pObserved, const PSFCache& cache, int iterations, const std::array<double, 3>& background)
    {
        const int width = int(pObserved->GetWidth());
        const int height = int(pObserved->GetHeight());

        std::array<double, channelCount> bgValues = {};
        std::copy_n(background.begin(), channelCount, bgValues.begin());
        const FPImage observed = ConvertBitmapToFPImage(pObserved);
        FPImage estimate(observed.size());
        // A positive seed lets samples at/below the background participate in reconstruction.
        // One native channel unit is independent of the numerical division guard.
        constexpr double initializationFloor = 1.0;
        for (size_t i = 0; i < estimate.size(); ++i)
            estimate[i] = std::max(observed[i] - bgValues[i % channelCount], initializationFloor);
        FPImage predicted;
        FPImage correction;
        FPImage ratio(width * height * channelCount, 0.0);
        

        FPImage ones(width * height * channelCount, 1.0); 
        FPImage normalization;
        ApplyHT(ones, normalization, width, height, cache);

        for ( int iteration = 0; iteration < iterations; ++iteration )
        {
            ApplyH(estimate, predicted, width, height, cache);

            for ( int y = 0; y < height; ++y )
            {
                for ( int x = 0; x < width; ++x )
                {
                    int pixelIndex = (y * width + x) * channelCount;
                    for ( uint32_t c = 0; c < channelCount; ++c )
                    {
                        ratio[pixelIndex + c] = observed[pixelIndex + c] / std::max(predicted[pixelIndex + c] + bgValues[c], epsilon);
                    }
                }
            }

            ApplyHT(ratio, correction, width, height, cache);

            for ( int y = 0; y < height; ++y )
            {
                for ( int x = 0; x < width; ++x )
                {
                    int pixelIndex = (y * width + x) * channelCount;

                    for ( uint32_t c = 0; c < channelCount; ++c )
                    {
                        estimate[pixelIndex + c] *=
                            correction[pixelIndex + c] /
                            std::max(normalization[pixelIndex + c], epsilon);

                        estimate[pixelIndex + c] = std::max(0.0, estimate[pixelIndex + c]);
                    }
                }
            }
        }

        return ConvertFPImageToBitmap(estimate, width, height, bgValues);
    }

public:
    DeconvTransformImpl(std::shared_ptr<Bitmap<pixelFormat>> pSrcBitmap, const Settings& settings)
        : DeconvTransform(pSrcBitmap, settings)
    {
        ValidateSettings();
    }

    virtual void Run() override
    {
        ValidateSettings();
        if (!_pSrcBitmap)
            throw std::invalid_argument("DeconvTransform: source bitmap is null");
        _pDstBitmap = _pSrcBitmap->Clone();
        if (_settings._iterations == 0 || _settings._intensity == 0.0)
            return;
        const auto width = _pSrcBitmap->GetWidth();
        const auto height = _pSrcBitmap->GetHeight();

        auto pSrcBitmap = std::static_pointer_cast<Bitmap<pixelFormat>>(_pSrcBitmap);

        const size_t memoryLimit = DeconvTransform::PSFMemoryLimitBytes;
        auto psfCache = FindPreparedPSFs(pSrcBitmap, _settings, memoryLimit);
        if (!psfCache)
        {
            constexpr PixelFormat grayFormat = ConstructPixelFormat(PixelFormatTraits<pixelFormat>::bitsPerChannel, 1);
            auto pGraySrcBitmap = std::static_pointer_cast<Bitmap<grayFormat>>(Converter::Convert(pSrcBitmap, grayFormat));

            std::vector<Star> stars = FindStars(pGraySrcBitmap, _settings._thresholdPercents, _settings._minStarSize, _settings._maxStarSize);
            FilterClippedStars(stars, width, height);


            PositionToStarAndMomentsMap starMomentsMap;
            FilterStarsWithInvalidMoments(stars, starMomentsMap);

            FilterStarsTooFarFromMedian(stars, starMomentsMap);

            if ( stars.empty() )
                return;

            auto prepared = std::make_shared<PSFCache>(width, height, memoryLimit);

            std::vector<Triangle> triangles;
            std::vector<PointD> hullPoints;
            bool triangulated = false;
            if (stars.size() >= 3)
            {
                try
                {
                    TriangulateStars(stars, triangles, hullPoints);
                    triangulated = !triangles.empty();
                }
                catch (const std::runtime_error& error)
                {
                    if (std::string(error.what()) != "not triangulation")
                        throw;
                }
            }
            if (triangulated)
            {
                std::vector<int> triangleIndices;
                RasterizeTriangles(triangles, width, height, triangleIndices);
                prepared->Generate(triangles, hullPoints, triangleIndices, starMomentsMap, width, height, _settings._psfCovarianceStep, _settings._targetSigma);
            }
            else
            {
                // Sparse or collinear stars: use a global PSF from their mean covariance.
                Star::MomentMatrix mean;
                for (const auto& star : stars)
                {
                    mean.xx += star.m.xx / stars.size();
                    mean.yy += star.m.yy / stars.size();
                    mean.xy += star.m.xy / stars.size();
                }
                const auto moments = CalculateStarMoments(mean);
                if (!moments)
                    return;
                prepared->GenerateFromOneStar(*moments, width, height, _settings._targetSigma);
            }

            psfCache = prepared;
            StorePreparedPSFs(pSrcBitmap, _settings, psfCache, memoryLimit);
        }
        auto restored = LucyRichardson(pSrcBitmap, *psfCache, _settings._iterations, _settings._background);
        for (uint32_t y = 0; y < height; ++y)
        {
            auto src = pSrcBitmap->GetScanline(y);
            auto dst = restored->GetScanline(y);
            for (size_t i = 0; i < size_t(width) * channelCount; ++i)
                dst[i] = static_cast<ChannelType>(std::clamp(
                    double(src[i]) + _settings._intensity * (double(dst[i]) - src[i]) + 0.5,
                    0.0, double(std::numeric_limits<ChannelType>::max())));
        }
        _pDstBitmap = restored;
    }

    virtual void ValidateSettings() override
    {
        if (!std::isfinite(_settings._thresholdPercents) || _settings._thresholdPercents < 0.0 || _settings._thresholdPercents > 100.0
            || _settings._minStarSize <= 0 || _settings._maxStarSize < _settings._minStarSize
            || _settings._iterations < 0 || !std::isfinite(_settings._intensity)
            || _settings._intensity < 0.0 || _settings._intensity > 1.0
            || !std::isfinite(_settings._psfCovarianceStep) || _settings._psfCovarianceStep <= 0.0
            || _settings._psfCovarianceStep > 1.0
            || !std::isfinite(_settings._targetSigma) || _settings._targetSigma < 0.3 || _settings._targetSigma > 20.0)
            throw std::invalid_argument("DeconvTransform: invalid settings");
        for (double background : _settings._background)
            if (!std::isfinite(background) || background < 0.0
                || background > double(std::numeric_limits<ChannelType>::max()))
                throw std::invalid_argument("DeconvTransform: background outside channel range");
        if (_pSrcBitmap && _pSrcBitmap->GetPixelFormat() != pixelFormat)
            throw std::invalid_argument("DeconvTransform: incompatible source pixel format");
    }
};


DeconvTransform::DeconvTransform(IBitmapPtr pSrcBitmap, const Settings& settings)
    : BaseTransform(pSrcBitmap)
    , _settings(settings)
{
}

std::shared_ptr<DeconvTransform> DeconvTransform::Create(IBitmapPtr pSrcBitmap, const Settings& settings)
{
    if (!pSrcBitmap)
        throw std::invalid_argument("DeconvTransform: source bitmap is null");
    switch ( pSrcBitmap->GetPixelFormat() )
    {
        case PixelFormat::RGB24:
            return std::make_shared<DeconvTransformImpl<PixelFormat::RGB24>>(std::static_pointer_cast<Bitmap<PixelFormat::RGB24>>(pSrcBitmap), settings);
        case PixelFormat::RGB48:
            return std::make_shared<DeconvTransformImpl<PixelFormat::RGB48>>(std::static_pointer_cast<Bitmap<PixelFormat::RGB48>>(pSrcBitmap), settings);
        case PixelFormat::Gray8:
            return std::make_shared<DeconvTransformImpl<PixelFormat::Gray8>>(std::static_pointer_cast<Bitmap<PixelFormat::Gray8>>(pSrcBitmap), settings);
        case PixelFormat::Gray16:
            return std::make_shared<DeconvTransformImpl<PixelFormat::Gray16>>(std::static_pointer_cast<Bitmap<PixelFormat::Gray16>>(pSrcBitmap), settings);

        default:
            throw std::invalid_argument("DeconvTransform: Unsupported pixel format");
    }
}

std::shared_ptr<DeconvTransform> DeconvTransform::Create(PixelFormat pixelFormat, const Settings& settings)
{
    switch ( pixelFormat )
    {
        case PixelFormat::RGB24:
            return std::make_shared<DeconvTransformImpl<PixelFormat::RGB24>>(nullptr, settings);
        case PixelFormat::RGB48:
            return std::make_shared<DeconvTransformImpl<PixelFormat::RGB48>>(nullptr, settings);
        case PixelFormat::Gray8:
            return std::make_shared<DeconvTransformImpl<PixelFormat::Gray8>>(nullptr, settings);
        case PixelFormat::Gray16:
            return std::make_shared<DeconvTransformImpl<PixelFormat::Gray16>>(nullptr, settings);

        default:
            throw std::invalid_argument("DeconvTransform: Unsupported pixel format");
    }
}

IBitmapPtr DeconvTransform::ApplyTransform(IBitmapPtr pSrcBitmap, const Settings& settings)
{
    auto pDeconvTransform = Create(pSrcBitmap, settings);
    return pDeconvTransform->RunAndGetBitmap();
}

DeconvTransform::Settings DeconvTransform::Interpolate(const Settings& a, const Settings& b, double t)
{
    if (!std::isfinite(t) || t < 0.0 || t > 1.0)
        throw std::invalid_argument("DeconvTransform: interpolation parameter must be in [0, 1]");
    Settings result;
    result._thresholdPercents = std::lerp(a._thresholdPercents, b._thresholdPercents, t);
    result._minStarSize = static_cast<int>(std::round(std::lerp(double(a._minStarSize), double(b._minStarSize), t)));
    result._maxStarSize = static_cast<int>(std::round(std::lerp(double(a._maxStarSize), double(b._maxStarSize), t)));
    result._iterations = static_cast<int>(std::round(std::lerp(double(a._iterations), double(b._iterations), t)));
    result._intensity = a._intensity + (b._intensity - a._intensity) * t;
    result._psfCovarianceStep = std::lerp(a._psfCovarianceStep, b._psfCovarianceStep, t);
    result._targetSigma = std::lerp(a._targetSigma, b._targetSigma, t);
    for (size_t c = 0; c < result._background.size(); ++c)
        result._background[c] = std::lerp(a._background[c], b._background[c], t);
    return result;
}

ACMB_NAMESPACE_END