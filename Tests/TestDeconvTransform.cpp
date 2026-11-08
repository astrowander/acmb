#include "test.h"
#include "testtools.h"
#include "../Transforms/DeconvTransform.h"
#include "../Transforms/DeconvPSF.h"
#include "../Transforms/DeconvOperators.h"
#include <random>
#include <tbb/global_control.h>
#include "../Registrator/registrator.h"
#include <cmath>

ACMB_TESTS_NAMESPACE_BEGIN

template<typename F>
static bool ThrowsInvalidArgument(F action)
{
    try { action(); }
    catch (const std::invalid_argument&) { return true; }
    catch (...) { return false; }
    return false;
}

static IBitmapPtr MakeDeconvImage(int starCount = 0)
{
    auto image = IBitmap::Create(96, 64, PixelFormat::Gray16);
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 96; ++x)
        {
            double value = 1000;
            for (int star = 0; star < starCount; ++star)
            {
                double dx = double(x) - (20 + 24 * star);
                double dy = double(y) - 32;
                value += 10000 * std::exp(-(dx * dx + dy * dy) / 4.0);
            }
            image->SetChannel(x, y, 0, uint32_t(value + 0.5));
        }
    return image;
}

// Reference covariance: independent isotropic Gaussian plus a uniform line segment.
static Star::MomentMatrix ReferenceCovariance(double sigma, double length, double angle)
{
    const double c = std::cos(angle), s = std::sin(angle);
    return {sigma * sigma + length * length * c * c / 12,
            sigma * sigma + length * length * s * s / 12,
            length * length * c * s / 12};
}

static bool CheckPSFCovariance(const PSF& kernel, const Star::MomentMatrix& expected, double tolerance)
{
    double mass = 0, cx = 0, cy = 0;
    for (int y = 0; y < kernel.size; ++y)
        for (int x = 0; x < kernel.size; ++x)
        {
            const double w = kernel(y, x);
            if (!std::isfinite(w) || w < 0)
                return false;
            mass += w;
            cx += (x - kernel.size / 2) * w;
            cy += (y - kernel.size / 2) * w;
        }
    if (std::abs(mass - 1) > 1e-12)
        return false;
    cx /= mass;
    cy /= mass;
    Star::MomentMatrix measured;
    for (int y = 0; y < kernel.size; ++y)
        for (int x = 0; x < kernel.size; ++x)
        {
            const double dx = x - kernel.size / 2 - cx;
            const double dy = y - kernel.size / 2 - cy;
            measured.xx += kernel(y, x) * dx * dx / mass;
            measured.yy += kernel(y, x) * dy * dy / mass;
            measured.xy += kernel(y, x) * dx * dy / mass;
        }
    const bool valid = std::abs(cx) < 1e-12 && std::abs(cy) < 1e-12
        && std::abs(measured.xx - expected.xx) <= tolerance
        && std::abs(measured.yy - expected.yy) <= tolerance
        && std::abs(measured.xy - expected.xy) <= tolerance;
    if (!valid)
        std::cout << "Covariance expected (xx, yy, xy): " << expected.xx << ", " << expected.yy << ", " << expected.xy
                  << "; measured: " << measured.xx << ", " << measured.yy << ", " << measured.xy
                  << "; tolerance: " << tolerance << std::endl;
    return valid;
}

static bool CheckCovarianceRoundTrip(const Star::MomentMatrix& expected, double tolerance)
{
    const auto parameters = CalculateStarMoments(expected);
    if (!parameters || !std::isfinite(parameters->sigma) || parameters->sigma <= 0
        || !std::isfinite(parameters->L) || !std::isfinite(parameters->theta))
    {
        std::cout << "No usable PSF parameters for covariance: " << expected.xx << ", " << expected.yy << ", " << expected.xy << std::endl;
        return false;
    }
    const auto kernel = MakeEllipticalPSF(CalcEllipticalKernelSize(*parameters), *parameters);
    return CheckPSFCovariance(kernel, expected, tolerance);
}

static IBitmapPtr MakeSpatialPSFImage()
{
    auto image = IBitmap::Create(96, 96, PixelFormat::Gray16);
    for (uint32_t y = 0; y < 96; ++y)
        for (uint32_t x = 0; x < 96; ++x)
        {
            double value = 1000;
            for (int i = 0; i < 4; ++i)
            {
                const double dx = double(x) - (i % 2 ? 73 : 22), dy = double(y) - (i / 2 ? 73 : 22);
                const double angle = 0.15 + i * 0.25, c = std::cos(angle), s = std::sin(angle);
                const double u = c * dx + s * dy, v = -s * dx + c * dy;
                const double major = 2.2 + 0.15 * i;
                value += 10000 * std::exp(-0.5 * (u * u / (major * major) + v * v / 2.25));
            }
            image->SetChannel(x, y, 0, uint32_t(value + 0.5));
        }
    return image;
}

struct OperatorTestCache
{
    std::vector<PSF> kernels;
    std::vector<int> indices;
    explicit OperatorTestCache(int width, int height, bool large = false)
    {
        kernels.push_back({1, {1}});
        kernels.push_back({3, {0, 0.1, 0, 0.2, 0.3, 0.1, 0, 0.3, 0}});
        PSF medium{7, std::vector<double>(49)};
        double mass = 0;
        for (size_t i = 0; i < medium.data.size(); ++i)
            mass += (medium.data[i] = 1 + double((i * 13) % 11));
        for (double& value : medium.data) value /= mass;
        kernels.push_back(medium);
        if (large)
        {
            PSF wide{129, std::vector<double>(129 * 129)};
            wide(64, 64) = 0.4;
            wide(64, 0) = 0.2;
            wide(0, 64) = 0.2;
            wide(128, 64) = 0.2;
            kernels.push_back(std::move(wide));
        }
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                indices.push_back(large && x % 64 == 0 && y % 32 == 0 ? 3
                    : ((x / 5 + y / 3) % 11 == 0 ? -1 : (x * 3 + y * 7) % 3));
        if (!large) indices.front() = 1;
    }
    const PSF& GetPSF(int i) const
    {
        static const PSF empty;
        return indices[i] < 0 ? empty : kernels[indices[i]];
    }
    int GetMaxRadius() const { return kernels.back().size / 2; }
};

// Original scalar scatter/gather order is the oracle for exact operator equivalence.
template<size_t Channels>
static std::vector<double> SerialPSFOperator(const std::vector<double>& input, int width, int height,
    const OperatorTestCache& cache, bool transpose)
{
    std::vector<double> result(input.size());
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
        {
            const auto& psf = cache.GetPSF(y * width + x);
            for (int py = 0; py < psf.size; ++py)
                for (int px = 0; px < psf.size; ++px)
                {
                    const int xx = x + px - psf.size / 2, yy = y + py - psf.size / 2;
                    if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
                    for (size_t c = 0; c < Channels; ++c)
                    {
                        const size_t source = (size_t(y) * width + x) * Channels + c;
                        const size_t destination = (size_t(yy) * width + xx) * Channels + c;
                        if (transpose) result[source] += input[destination] * psf(py, px);
                        else result[destination] += input[source] * psf(py, px);
                    }
                }
        }
    return result;
}

template<size_t Channels>
static bool CheckParallelOperators(int width, int height, bool large = false)
{
    OperatorTestCache cache(width, height, large);
    std::vector<double> x(size_t(width) * height * Channels), y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
    {
        x[i] = (int(i * 17 % 257) - 128) / 29.0;
        y[i] = (int(i * 23 % 131) - 65) / 31.0;
    }
    const auto referenceH = SerialPSFOperator<Channels>(x, width, height, cache, false);
    const auto referenceHT = SerialPSFOperator<Channels>(y, width, height, cache, true);
    std::vector<double> serialH, serialHT, hx(x.size() + 17, 123), hty(x.size() + 17, 123);
    {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 1);
        detail::ApplyPSFForward<Channels>(x, serialH, width, height, cache);
        detail::ApplyPSFTranspose<Channels>(y, serialHT, width, height, cache);
    }
    detail::ApplyPSFForward<Channels>(x, hx, width, height, cache);
    detail::ApplyPSFTranspose<Channels>(y, hty, width, height, cache);
    double lhs = 0, rhs = 0;
    for (size_t i = 0; i < x.size(); ++i) { lhs += hx[i] * y[i]; rhs += x[i] * hty[i]; }
    const bool valid = hx == referenceH && hty == referenceHT && serialH == hx && serialHT == hty
        && std::abs(lhs - rhs) <= 1e-10 * std::max({1.0, std::abs(lhs), std::abs(rhs)});
    if (!valid) std::cout << "Operator mismatch: " << width << 'x' << height << ", channels=" << Channels << std::endl;
    return valid;
}

BEGIN_SUITE(DeconvTransform)

BEGIN_TEST(EmptyStarsAndReusedTransform)
auto image = MakeDeconvImage();
auto transform = DeconvTransform::Create(MakeDeconvImage(1), {});
EXPECT_TRUE(transform->RunAndGetBitmap() != nullptr);
transform->SetSrcBitmap(image);
EXPECT_TRUE(BitmapsAreEqual(image, transform->RunAndGetBitmap()));
END_TEST

BEGIN_TEST(CollinearStars)
auto image = MakeDeconvImage(3);
Registrator detector(10, 5, 25);
detector.Registrate(image);
size_t count = 0;
for (const auto& stars : detector.GetStars())
    count += stars.size();
EXPECT_TRUE(count == 3);
auto result = DeconvTransform::ApplyTransform(image, {});
EXPECT_TRUE(result != nullptr);
EXPECT_TRUE(!BitmapsAreEqual(image, result));
END_TEST

BEGIN_TEST(IdentitySettings)
auto image = MakeDeconvImage(1);
DeconvTransform::Settings settings;
settings._iterations = 0;
EXPECT_TRUE(BitmapsAreEqual(image, DeconvTransform::ApplyTransform(image, settings)));
settings._iterations = 8;
settings._intensity = 0;
EXPECT_TRUE(BitmapsAreEqual(image, DeconvTransform::ApplyTransform(image, settings)));
END_TEST

BEGIN_TEST(BlendAndExposure)
auto image = MakeDeconvImage(1);
DeconvTransform::Settings settings;
settings._background[0] = 1000;
auto full = DeconvTransform::ApplyTransform(image, settings);
settings._intensity = 0.5;
auto half = DeconvTransform::ApplyTransform(image, settings);
for (uint32_t y = 0; y < 64; ++y)
    for (uint32_t x = 0; x < 96; ++x)
        EXPECT_TRUE(half->GetChannel(x, y, 0) == uint32_t((image->GetChannel(x, y, 0) + full->GetChannel(x, y, 0)) / 2.0 + 0.5));
// The positive one-unit seed may leave a one-unit residual after finite iterations.
EXPECT_TRUE(std::abs(double(full->GetChannel(0, 0, 0)) - 1000) <= 1);
END_TEST

BEGIN_TEST(SettingsInterpolation)
DeconvTransform::Settings a{10, 5, 25, 8, 0, {100, 200, 300}};
DeconvTransform::Settings b{20, 9, 35, 12, 1, {300, 400, 500}};
a._psfCovarianceStep = 0.01; b._psfCovarianceStep = 0.09;
a._targetSigma = 1; b._targetSigma = 2;
auto mid = DeconvTransform::Interpolate(a, b, 0.5);
EXPECT_TRUE(mid._thresholdPercents == 15 && mid._minStarSize == 7 && mid._maxStarSize == 30 && mid._iterations == 10 && mid._intensity == 0.5);
EXPECT_TRUE((mid._background == std::array<double, 3>{200, 300, 400}));
EXPECT_NEAR(0.05, mid._psfCovarianceStep, 1e-12);
EXPECT_EQ(1.5, mid._targetSigma);
auto end = DeconvTransform::Interpolate(a, b, 1);
EXPECT_TRUE(end._background == b._background);
EXPECT_TRUE(end._thresholdPercents == b._thresholdPercents && end._minStarSize == b._minStarSize && end._maxStarSize == b._maxStarSize && end._iterations == b._iterations && end._intensity == b._intensity);
END_TEST

BEGIN_TEST(Validation)
for (int field = 0; field < 15; ++field)
{
    auto invalid = [field]()
    {
        DeconvTransform::Settings settings;
        switch (field)
        {
        case 0: settings._thresholdPercents = std::numeric_limits<double>::quiet_NaN(); break;
        case 1: settings._minStarSize = 0; break;
        case 2: settings._maxStarSize = 1; break;
        case 3: settings._iterations = -1; break;
        case 4: settings._intensity = 1.1; break;
        case 5: settings._thresholdPercents = 101; break;
        case 6: settings._background[0] = -1; break;
        case 7: settings._background[1] = std::numeric_limits<double>::infinity(); break;
        case 8: settings._background[2] = 65536; break;
        case 9: settings._psfCovarianceStep = 0; break;
        case 10: settings._psfCovarianceStep = std::numeric_limits<double>::quiet_NaN(); break;
        case 11: settings._psfCovarianceStep = 1.1; break;
        case 12: settings._targetSigma = 0; break;
        case 13: settings._targetSigma = 21; break;
        case 14: settings._targetSigma = std::numeric_limits<double>::quiet_NaN(); break;
        }
        DeconvTransform::Create(PixelFormat::Gray16, settings);
    };
    EXPECT_TRUE(ThrowsInvalidArgument(invalid));
}
auto nullSource = []() { DeconvTransform::Create(nullptr, {}); };
EXPECT_TRUE(ThrowsInvalidArgument(nullSource));
auto wrongFormat = []()
{
    auto transform = DeconvTransform::Create(PixelFormat::Gray16, {});
    transform->SetSrcBitmap(IBitmap::Create(16, 16, PixelFormat::RGB24));
};
EXPECT_TRUE(ThrowsInvalidArgument(wrongFormat));
auto missingSource = []() { DeconvTransform::Create(PixelFormat::Gray16, {})->Run(); };
EXPECT_TRUE(ThrowsInvalidArgument(missingSource));
END_TEST

BEGIN_TEST(PositiveInitializationAndRawObservations)
auto image = MakeDeconvImage(1);
image->SetChannel(20, 32, 0, 0);
DeconvTransform::Settings settings;
settings._background[0] = 1000;
auto dark = DeconvTransform::ApplyTransform(image, settings);
EXPECT_TRUE(dark->GetChannel(20, 32, 0) > 1000);
image->SetChannel(20, 32, 0, 900);
auto lessDark = DeconvTransform::ApplyTransform(image, settings);
// Both observations are below the background, but must contribute differently to fitting.
EXPECT_TRUE(dark->GetChannel(21, 32, 0) != lessDark->GetChannel(21, 32, 0));
END_TEST

BEGIN_TEST(FaintStructureRecovery)
auto image = MakeDeconvImage(1);
for (uint32_t y = 0; y < 64; ++y)
    for (uint32_t x = 0; x < 96; ++x)
    {
        double r2 = std::pow(double(x) - 62, 2) + std::pow(double(y) - 32, 2);
        // A Gaussian signal with variance 16 blurred by a unit-flux Gaussian of variance 2.
        double faint = 120.0 * 16.0 / 18.0 * std::exp(-r2 / 36.0);
        int noise = int((x * 17 + y * 13) % 5) - 2;
        image->SetChannel(x, y, 0, uint32_t(image->GetChannel(x, y, 0) + faint + noise + 0.5));
    }
DeconvTransform::Settings settings;
settings._background[0] = 1000;
auto result = DeconvTransform::ApplyTransform(image, settings);
double observedError = 0, restoredError = 0;
for (uint32_t y = 22; y <= 42; ++y)
    for (uint32_t x = 52; x <= 72; ++x)
    {
        double r2 = std::pow(double(x) - 62, 2) + std::pow(double(y) - 32, 2);
        // The correction removes variance 1, leaving the circular target variance 1.
        double truth = 1000 + 120 * 16.0 / 17.0 * std::exp(-r2 / 34.0);
        observedError += std::pow(double(image->GetChannel(x, y, 0)) - truth, 2);
        restoredError += std::pow(double(result->GetChannel(x, y, 0)) - truth, 2);
    }
EXPECT_TRUE(restoredError < observedError);
END_TEST

BEGIN_TEST(PerChannelBackground)
auto gray = MakeDeconvImage(1);
auto rgb = IBitmap::Create(96, 64, PixelFormat::RGB48);
for (uint32_t y = 0; y < 64; ++y)
    for (uint32_t x = 0; x < 96; ++x)
        for (uint32_t c = 0; c < 3; ++c)
            rgb->SetChannel(x, y, c, gray->GetChannel(x, y, 0) + c * 1000);
DeconvTransform::Settings settings;
settings._background = {1000, 2000, 3000};
auto result = DeconvTransform::ApplyTransform(rgb, settings);
for (uint32_t c = 0; c < 3; ++c)
    EXPECT_TRUE(std::abs(double(result->GetChannel(0, 0, c)) - settings._background[c]) <= 1);
END_TEST

BEGIN_TEST(CovarianceRoundTripWellSampled)
// Control cases: negligible sampling/truncation error and exactly represented parameters.
for (double angle : {0.0, 0.4, -0.6, 1.2})
    EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(2, 6, angle), 0.002));
EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(2, 0, 0), 0.002));
END_TEST

BEGIN_TEST(CovarianceRoundTripRotation)
// Absolute covariance budget of 0.005 pixel^2, well above truncation error at these widths.
for (double angle : {0.049, 0.449, -0.449, 0.7853981633974483, 1.5707963267948966})
    EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(1.04, 6, angle), 0.005));
END_TEST

BEGIN_TEST(CovarianceRoundTripNarrowKernels)
// A 0.002 pixel^2 budget detects collapse to a delta and point-sampling bias.
for (double sigma : {0.04, 0.3, 0.45, 0.7})
    EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(sigma, 0, 0), 0.002));
for (double angle : {0.0, 0.449, -0.449})
    EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(0.3, 6, angle), 0.002));
END_TEST

BEGIN_TEST(CovarianceRoundTripNoisyStar)
// Fixed seed makes noise reproducible; use a bright, unsaturated, subpixel-centred star.
std::mt19937 generator(314159);
for (double angle : {0.449, -0.449})
{
    auto image = IBitmap::Create(96, 96, PixelFormat::Gray16);
    const double c = std::cos(angle), s = std::sin(angle);
    for (uint32_t y = 0; y < 96; ++y)
        for (uint32_t x = 0; x < 96; ++x)
        {
            const double dx = double(x) - 40.35, dy = double(y) - 43.6;
            const double u = c * dx + s * dy, v = -s * dx + c * dy;
            const int noise = int(generator() % 5) - 2;
            const double value = 1000 + 12000 * std::exp(-0.5 * (u * u / 9 + v * v / 2.25)) + noise;
            image->SetChannel(x, y, 0, uint32_t(value + 0.5));
        }
    Registrator detector(10, 3, 40);
    detector.Registrate(image);
    const auto& stars = detector.GetStars()[0];
    EXPECT_TRUE(!stars.empty());
    if (!stars.empty())
    {
        const auto& star = stars.front();
        EXPECT_NEAR(40.35, star.center.x, 0.03);
        EXPECT_NEAR(43.6, star.center.y, 0.03);
        // Check measurement against the independent analytic covariance before the PSF round trip.
        EXPECT_NEAR(9 * c * c + 2.25 * s * s, star.m.xx, 0.15);
        EXPECT_NEAR(9 * s * s + 2.25 * c * c, star.m.yy, 0.15);
        EXPECT_NEAR(6.75 * c * s, star.m.xy, 0.15);
        EXPECT_TRUE(CheckCovarianceRoundTrip(star.m, 0.005));
    }
}
END_TEST

BEGIN_TEST(CovarianceRejectsInvalidMatrices)
const double nan = std::numeric_limits<double>::quiet_NaN();
const double inf = std::numeric_limits<double>::infinity();
const std::array<Star::MomentMatrix, 14> invalid = {{
    {0, 0, 0}, {1, 0, 0}, {-1, 1, 0}, {1, -1, 0}, {1, 1, 2}, {1, 1, 1},
    {nan, 1, 0}, {1, nan, 0}, {1, 1, nan},
    {inf, 1, 0}, {1, inf, 0}, {1, 1, inf}, {1, 1, -inf},
    {-1, -1, 0}
}};
for (size_t i = 0; i < invalid.size(); ++i)
{
    // Do not generate a kernel from accepted invalid parameters (size conversion can be undefined).
    const bool rejected = !CalculateStarMoments(invalid[i]).has_value();
    if (!rejected)
        std::cout << "Accepted invalid covariance case " << i << std::endl;
    EXPECT_TRUE(rejected);
}
END_TEST

BEGIN_TEST(CovarianceDecompositionExtremeScales)
for (double scale : {1.0, 1e100, 1e300})
{
    const auto moments = CalculateStarMoments({4 * scale, scale, 0});
    EXPECT_TRUE(moments.has_value());
    if (moments)
    {
        EXPECT_TRUE(std::isfinite(moments->theta) && std::isfinite(moments->L) && std::isfinite(moments->sigma));
        EXPECT_NEAR(1.0, moments->sigma / std::sqrt(scale), 1e-12);
        EXPECT_NEAR(6.0, moments->L / std::sqrt(scale), 1e-12);
    }
}
// Small positive eigenvalues must not disappear through trace subtraction.
const auto anisotropic = CalculateStarMoments({1e20, 1, 0});
EXPECT_TRUE(anisotropic.has_value());
if (anisotropic)
    EXPECT_NEAR(1.0, anisotropic->sigma, 1e-12);
END_TEST

BEGIN_TEST(KernelSizeValidation)
const double nan = std::numeric_limits<double>::quiet_NaN();
const double inf = std::numeric_limits<double>::infinity();
for (const auto& parameters : std::array<std::array<double, 2>, 6>{{
    {nan, 1}, {1, nan}, {inf, 1}, {1, inf}, {-1, 1}, {1, -1}}})
    EXPECT_TRUE(ThrowsInvalidArgument([&]() { CalcKernelSize(parameters[0], parameters[1]); }));
EXPECT_EQ(1, CalcKernelSize(0, 0));
EXPECT_EQ(23, CalcKernelSize(2, 6));
const int maxSize = static_cast<int>(std::sqrt(double(std::numeric_limits<int>::max())));
const int maxRadius = (maxSize - 1) / 2;
EXPECT_EQ(2 * maxRadius + 1, CalcKernelSize(0, 2.0 * maxRadius));
for (double length : {2.0 * (maxRadius + 1), std::numeric_limits<double>::max()})
{
    bool rejected = false;
    try { CalcKernelSize(0, length); }
    catch (const std::length_error&) { rejected = true; }
    EXPECT_TRUE(rejected);
}
bool rejected = false;
try { CalcKernelSize(std::numeric_limits<double>::max(), 0); }
catch (const std::length_error&) { rejected = true; }
EXPECT_TRUE(rejected);
END_TEST

BEGIN_TEST(PSFParameterPrecision)
for (double sigma : {0.04, 0.3, 1.04, 2.037})
    for (double angle : {0.049, -0.449, 0.7853981633974483, 1.5707963267948966})
    {
        const auto parameters = CalculateStarMoments(ReferenceCovariance(sigma, 6.0137, angle));
        EXPECT_TRUE(parameters.has_value());
        if (parameters)
        {
            EXPECT_NEAR(sigma, parameters->sigma, 1e-11);
            EXPECT_NEAR(6.0137, parameters->L, 1e-11);
            EXPECT_NEAR(angle, parameters->theta, 1e-11);
        }
    }
END_TEST

BEGIN_TEST(PSFCacheCovarianceApproximation)
const auto base = ReferenceCovariance(1.04, 6.0137, 0.449);
const auto key = CalculatePSFCacheKey(base);
EXPECT_TRUE(key.has_value());
if (key)
{
    const double step = psfCacheCovarianceStep;
    const Star::MomentMatrix center{key->xx * step, key->yy * step, key->xy * step};
    const Star::MomentMatrix first{center.xx - 0.49 * step, center.yy + 0.49 * step, center.xy - 0.49 * step};
    const Star::MomentMatrix second{center.xx + 0.49 * step, center.yy - 0.49 * step, center.xy + 0.49 * step};
    EXPECT_TRUE(CalculatePSFCacheKey(first) == key);
    EXPECT_TRUE(CalculatePSFCacheKey(second) == key);
    EXPECT_TRUE(std::abs(first.xx - second.xx) <= step);
    EXPECT_TRUE(std::abs(first.yy - second.yy) <= step);
    EXPECT_TRUE(std::abs(first.xy - second.xy) <= step);
    const auto parameters = CalculateStarMoments(first);
    EXPECT_TRUE(parameters.has_value());
    if (parameters)
    {
        // The representative kernel uses the first matrix, rather than the rounded bin centre.
        const auto kernel = MakePSF(CalcKernelSize(parameters->sigma, parameters->L),
                                    parameters->L, parameters->sigma, parameters->theta);
        EXPECT_TRUE(CheckPSFCovariance(kernel, first, 0.0001));
        EXPECT_TRUE(CheckPSFCovariance(kernel, second, step + 0.0001));
    }
    EXPECT_TRUE(CalculatePSFCacheKey({center.xx + 0.51 * step, center.yy, center.xy}) != key);
    EXPECT_TRUE(CalculatePSFCacheKey({center.xx, center.yy + 0.51 * step, center.xy}) != key);
    EXPECT_TRUE(CalculatePSFCacheKey({center.xx, center.yy, center.xy + 0.51 * step}) != key);
    // Covariance keys are continuous across the angle representation boundary.
    EXPECT_TRUE(CalculatePSFCacheKey(ReferenceCovariance(1.04, 6.0137, 1.5707963267948966 - 1e-8))
             == CalculatePSFCacheKey(ReferenceCovariance(1.04, 6.0137, -1.5707963267948966 + 1e-8)));
}
for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::max()})
{
    EXPECT_TRUE(!CalculatePSFCacheKey({invalid, 1, 0}));
    EXPECT_TRUE(!CalculatePSFCacheKey({1, invalid, 0}));
    EXPECT_TRUE(!CalculatePSFCacheKey({1, 1, invalid}));
}
END_TEST

BEGIN_TEST(DiscreteKernelCovarianceAccuracy)
for (double sigma : {0.04, 0.3, 0.45, 0.7, 1.04, 2.0})
    EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(sigma, 0, 0), 1e-8));
for (double sigma : {0.3, 0.7, 1.04, 2.0})
    for (double length : {2.3, 6.0137})
        for (double angle : {0.0, 0.449, -0.449, 0.7853981633974483, 1.5707963267948966})
            EXPECT_TRUE(CheckCovarianceRoundTrip(ReferenceCovariance(sigma, length, angle), 1e-8));
END_TEST

BEGIN_TEST(DiscreteKernelRejectsUnsupportedInput)
for (int size : {0, -1, 2})
    EXPECT_TRUE(ThrowsInvalidArgument([&]() { MakePSF(size, 0, 1, 0); }));
EXPECT_TRUE(ThrowsInvalidArgument([]() { MakePSF(3, 0, 0, 0); }));
EXPECT_TRUE(ThrowsInvalidArgument([]() { MakePSF(3, -1, 1, 0); }));
EXPECT_TRUE(ThrowsInvalidArgument([]() { MakePSF(3, 0, 1, std::numeric_limits<double>::quiet_NaN()); }));
bool rejected = false;
try { MakePSF(1, 0, 0.3, 0); }
catch (const std::domain_error&) { rejected = true; }
EXPECT_TRUE(rejected);
// On a 3x3 lattice, |xy| <= min(xx, yy). This thin rotated model violates that
// inequality despite fitting inside the bounding square, so the fit must reject it.
rejected = false;
try { MakePSF(3, 1, 0.01, std::atan(0.5)); }
catch (const std::domain_error&) { rejected = true; }
EXPECT_TRUE(rejected);
END_TEST

BEGIN_TEST(PreparedPSFReuseAndInvalidation)
ClearDeconvPSFReuseCache();
auto image = MakeSpatialPSFImage();
DeconvTransform::Settings settings;
settings._iterations = 1;
DeconvTransform::ApplyTransform(image, settings);
auto stats = GetDeconvPSFReuseCacheStats();
EXPECT_EQ(size_t(1), stats.builds);
EXPECT_EQ(size_t(1), stats.entries);
EXPECT_TRUE(stats.bytes > 0 && stats.bytes <= stats.limit);
settings._iterations = 2;
settings._intensity = 0.5;
settings._background[0] = 1000;
auto reused = DeconvTransform::ApplyTransform(image->Clone(), settings);
stats = GetDeconvPSFReuseCacheStats();
EXPECT_EQ(size_t(1), stats.builds);
EXPECT_EQ(size_t(1), stats.hits);
ClearDeconvPSFReuseCache();
auto fresh = DeconvTransform::ApplyTransform(image, settings);
EXPECT_TRUE(BitmapsAreEqual(fresh, reused));
image->SetChannel(0, 0, 0, 999);
DeconvTransform::ApplyTransform(image, settings);
EXPECT_EQ(size_t(2), GetDeconvPSFReuseCacheStats().builds);
settings._psfCovarianceStep = 0.1;
DeconvTransform::ApplyTransform(image, settings);
EXPECT_EQ(size_t(3), GetDeconvPSFReuseCacheStats().builds);
settings._thresholdPercents = 11;
DeconvTransform::ApplyTransform(image, settings);
EXPECT_EQ(size_t(4), GetDeconvPSFReuseCacheStats().builds);
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(ParallelPSFGenerationIsDeterministic)
auto image = MakeSpatialPSFImage();
DeconvTransform::Settings settings;
settings._iterations = 1;
ClearDeconvPSFReuseCache();
IBitmapPtr serial;
{
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 1);
    serial = DeconvTransform::ApplyTransform(image, settings);
}
ClearDeconvPSFReuseCache();
auto parallel = DeconvTransform::ApplyTransform(image, settings);
EXPECT_TRUE(BitmapsAreEqual(serial, parallel));
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(EllipticalGaussianProfileAndCovariance)
const auto covariance = ReferenceCovariance(1.5, 9, 0.4);
const auto moments = CalculateStarMoments(covariance);
EXPECT_TRUE(moments.has_value());
if (moments)
{
    const auto psf = MakeEllipticalPSF(CalcEllipticalKernelSize(*moments), *moments);
    EXPECT_TRUE(CheckPSFCovariance(psf, covariance, 1e-8));
    const int center = psf.size / 2;
    const double determinant = covariance.xx * covariance.yy - covariance.xy * covariance.xy;
    for (int y = -3; y <= 3; ++y)
        for (int x = -3; x <= 3; ++x)
        {
            const double expected = std::exp(-0.5 * (covariance.yy*x*x + covariance.xx*y*y - 2*covariance.xy*x*y) / determinant);
            EXPECT_NEAR(expected, psf(center+y, center+x) / psf(center, center), 0.002);
        }
}
END_TEST

BEGIN_TEST(CorrectionCovarianceSubtractsCircularTarget)
for (double angle : {0.0, 0.4, 1.2})
{
    const auto observed = CalculateStarMoments(ReferenceCovariance(1.5, 9, angle));
    EXPECT_TRUE(observed.has_value());
    if (!observed) continue;
    for (double target : {0.3, 1.0, 1.5, 2.0})
    {
        const auto correction = CalculateCorrectionMoments(*observed, target);
        const double removed = std::min(target*target, 2.0); // 2.25 - correction floor 0.25.
        auto expected = ReferenceCovariance(1.5, 9, angle);
        expected.xx -= removed; expected.yy -= removed;
        const auto kernel = MakeEllipticalPSF(CalcEllipticalKernelSize(correction), correction);
        EXPECT_TRUE(CheckPSFCovariance(kernel, expected, 1e-8));
        EXPECT_TRUE(correction.sigma >= 0.5);
    }
}
const auto narrow = CalculateCorrectionMoments({0.4, 0, 0.3}, 2.0);
EXPECT_EQ(0.3, narrow.sigma);
EXPECT_TRUE(ThrowsInvalidArgument([] { CalculateCorrectionMoments({0,0,1}, -1); }));
END_TEST

BEGIN_TEST(TargetWidthInvalidatesCorrectionPSFs)
ClearDeconvPSFReuseCache();
auto image = MakeDeconvImage(1);
DeconvTransform::Settings settings;
settings._background[0] = 1000;
const auto narrow = DeconvTransform::ApplyTransform(image, settings);
const auto before = GetDeconvPSFReuseCacheStats();
settings._targetSigma = 2;
const auto wide = DeconvTransform::ApplyTransform(image, settings);
const auto after = GetDeconvPSFReuseCacheStats();
EXPECT_EQ(before.builds + 1, after.builds);
EXPECT_EQ(before.hits, after.hits);
DeconvTransform::ApplyTransform(image, settings);
EXPECT_EQ(after.hits + 1, GetDeconvPSFReuseCacheStats().hits);
EXPECT_TRUE(!BitmapsAreEqual(narrow, wide));
EXPECT_TRUE(wide->GetChannel(20,32,0) < narrow->GetChannel(20,32,0));
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(EllipticalStarsMoveTowardCircularTarget)
for (double angle : {0.0, 0.45, 1.1, 1.5707963267948966})
    for (double offset : {0.0, 0.35})
    {
        auto image = IBitmap::Create(96, 96, PixelFormat::Gray16);
        const double cx = 48 + offset, cy = 48 - offset;
        const double c = std::cos(angle), s = std::sin(angle);
        for (uint32_t y = 0; y < 96; ++y)
            for (uint32_t x = 0; x < 96; ++x)
            {
                const double dx = x-cx, dy = y-cy;
                const double u = c*dx+s*dy, v = -s*dx+c*dy;
                image->SetChannel(x, y, 0, uint32_t(1000 + 6000*std::exp(-0.5*(u*u/9+v*v/2.25)) + 0.5));
            }
        DeconvTransform::Settings settings;
        settings._iterations = 100;
        settings._background[0] = 1000;
        settings._targetSigma = 1;
        settings._psfCovarianceStep = 0.001;
        const auto result = DeconvTransform::ApplyTransform(image, settings);
        double flux = 0, originalFlux = 0, mx = 0, my = 0;
        for (int y = 36; y <= 60; ++y)
            for (int x = 36; x <= 60; ++x)
            {
                const double value = std::max(0.0, double(result->GetChannel(x,y,0))-1000);
                originalFlux += double(image->GetChannel(x,y,0))-1000;
                flux += value; mx += x*value; my += y*value;
            }
        mx /= flux; my /= flux;
        Star::MomentMatrix measured;
        for (int y = 36; y <= 60; ++y)
            for (int x = 36; x <= 60; ++x)
            {
                const double value = std::max(0.0, double(result->GetChannel(x,y,0))-1000) / flux;
                measured.xx += value*(x-mx)*(x-mx);
                measured.yy += value*(y-my)*(y-my);
                measured.xy += value*(x-mx)*(y-my);
            }
        const double trace = measured.xx + measured.yy;
        const double difference = std::hypot(measured.xx-measured.yy, 2*measured.xy);
        const double axisRatio = std::sqrt((trace-difference)/(trace+difference));
        std::cout << "Angle " << angle << " offset " << offset << " ratio " << axisRatio << " variance " << trace/2 << " flux ratio " << flux/originalFlux << std::endl;
        // Finite RL iterations retain some latent source width. The input axis
        // ratio is 0.5; reconstruction must substantially reduce elongation.
        EXPECT_TRUE(axisRatio > 0.75);
        EXPECT_TRUE(trace/2 >= 1.0 && trace/2 < 2.2);
        EXPECT_NEAR(1.0, flux/originalFlux, 0.05);
        EXPECT_NEAR(cx, mx, 0.08);
        EXPECT_NEAR(cy, my, 0.08);
    }
END_TEST

BEGIN_TEST(CrowdedCoreRetainsCloseStarSeparation)
ClearDeconvPSFReuseCache();
auto image = IBitmap::Create(128, 128, PixelFormat::Gray16);
const std::vector<PointD> stars{{20,20}, {64,20}, {108,20}, {20,108}, {64,108}, {108,108},
    {46,50}, {50,50}, {78,50}, {82,50}, {62,78}, {66,78}};
for (uint32_t y = 0; y < 128; ++y)
    for (uint32_t x = 0; x < 128; ++x)
    {
        double value = 1000;
        for (const auto& star : stars)
        {
            const double dx = x-star.x, dy = y-star.y;
            value += 6000*std::exp(-0.5*(dx*dx/1.96 + dy*dy/9));
        }
        image->SetChannel(x,y,0,uint32_t(value+0.5));
    }
DeconvTransform::Settings settings;
settings._background[0] = 1000;
// Exercise the interactive default, not only a nearly converged solver.
int caseIndex = 0;
for (double target : {0.5, 1.0, 2.0, 1.0})
{
    settings._targetSigma = target;
    // Also check flux after further convergence at the default target width.
    settings._iterations = caseIndex++ == 3 ? 64 : 8;
    const auto restored = DeconvTransform::ApplyTransform(image, settings);
    for (const auto& center : std::vector<PointD>{{48,50}, {80,50}, {64,78}})
    {
        const int x = int(center.x), y = int(center.y);
        const auto ratio = [&](IBitmapPtr bitmap)
        {
            const double peaks = (double(bitmap->GetChannel(x-2,y,0)) + bitmap->GetChannel(x+2,y,0))/2 - 1000;
            return (double(bitmap->GetChannel(x,y,0))-1000)/peaks;
        };
        std::cout << "Target " << target << " pair valley/peak: " << ratio(image) << " -> " << ratio(restored) << std::endl;
        EXPECT_TRUE(ratio(restored) < ratio(image));
        double before = 0, after = 0;
        for (int yy = y-10; yy <= y+10; ++yy)
            for (int xx = x-9; xx <= x+9; ++xx)
            {
                before += double(image->GetChannel(xx,yy,0))-1000;
                after += double(restored->GetChannel(xx,yy,0))-1000;
            }
        // Known-background RL does not enforce source flux at each finite
        // iteration; the flux error must shrink as the fit converges.
        const double fluxTolerance = settings._iterations == 8 ? 0.1 : 0.02;
        EXPECT_NEAR(1.0, after/before, fluxTolerance);
    }
}
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(FixedPSFMemoryCapRejectsBeforeAllocation)
ClearDeconvPSFReuseCache();
CheckDeconvPSFMemoryBudget(DeconvTransform::PSFMemoryLimitBytes);
bool rejected = false;
try { CheckDeconvPSFMemoryBudget(DeconvTransform::PSFMemoryLimitBytes + 123); }
catch (const std::length_error&) { rejected = true; }
EXPECT_TRUE(rejected);
EXPECT_EQ(DeconvTransform::PSFMemoryLimitBytes + 123, GetDeconvPSFReuseCacheStats().rejectedBytes);
EXPECT_EQ(size_t(0), GetDeconvPSFReuseCacheStats().bytes);
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(PreparedPSFReuseMemoryBudget)
ClearDeconvPSFReuseCache();
DeconvTransform::Settings settings;
settings._iterations = 1;
auto first = MakeDeconvImage(1);
DeconvTransform::ApplyTransform(first, settings);
const auto before = GetDeconvPSFReuseCacheStats();
EXPECT_EQ(size_t(1073741824), before.limit);
EXPECT_TRUE(before.bytes > 0 && before.bytes <= DeconvTransform::PSFMemoryLimitBytes);
EXPECT_TRUE(before.lastFieldBytes > 0 && before.lastFieldBytes < before.bytes);
DeconvTransform::ApplyTransform(first, settings);
const auto after = GetDeconvPSFReuseCacheStats();
EXPECT_EQ(before.bytes, after.bytes);
EXPECT_EQ(before.hits + 1, after.hits);
EXPECT_EQ(size_t(0), after.rejectedBytes);
ClearDeconvPSFReuseCache();
END_TEST

BEGIN_TEST(CoarsePSFCachePreservesCovarianceBudget)
std::unordered_map<PSFCacheKey, PSF, PSFCacheKeyHasher> kernels;
size_t hits = 0;
for (double sigma : {0.75, 1.04, 1.5, 2.0})
    for (double length : {0.5, 2.3, 6.0137})
        for (int i = -15; i <= 15; ++i)
        {
            const auto covariance = ReferenceCovariance(sigma, length, i * 0.1);
            const auto key = CalculatePSFCacheKey(covariance);
            EXPECT_TRUE(key.has_value());
            if (!key) continue;
            auto found = kernels.find(*key);
            if (found == kernels.end())
            {
                const auto m = CalculateStarMoments(covariance);
                EXPECT_TRUE(m.has_value());
                if (!m) continue;
                found = kernels.emplace(*key, MakePSF(CalcKernelSize(m->sigma, m->L), m->L, m->sigma, m->theta)).first;
            }
            else ++hits;
            EXPECT_TRUE(CheckPSFCovariance(found->second, covariance, psfCacheCovarianceStep + 1e-8));
        }
EXPECT_TRUE(hits > 0);
END_TEST

BEGIN_TEST(ParallelOperatorsMatchScalarAndAreAdjoints)
for (const auto& size : std::array<Size, 7>{{{1, 1}, {1, 83}, {133, 1}, {127, 31}, {128, 32}, {129, 65}, {257, 67}}})
{
    EXPECT_TRUE(CheckParallelOperators<1>(size.width, size.height));
    EXPECT_TRUE(CheckParallelOperators<3>(size.width, size.height));
}
// The 129-wide kernels exceed a tile and the image height; exercise long halos and clipping.
EXPECT_TRUE(CheckParallelOperators<1>(131, 67, true));
EXPECT_TRUE(CheckParallelOperators<3>(131, 67, true));
END_TEST

BEGIN_TEST(ParallelOperatorsMatchExplicitMatrix)
constexpr int width = 5, height = 4, pixels = width * height;
OperatorTestCache cache(width, height);
std::vector<double> matrix(pixels * pixels), x(pixels), y(pixels), hx, hty;
for (int source = 0; source < pixels; ++source)
{
    const auto& psf = cache.GetPSF(source);
    for (int destination = 0; destination < pixels; ++destination)
    {
        const int px = destination % width - source % width + psf.size / 2;
        const int py = destination / width - source / width + psf.size / 2;
        if (px >= 0 && py >= 0 && px < psf.size && py < psf.size)
            matrix[destination * pixels + source] = psf(py, px);
    }
    x[source] = (source - 8) / 7.0;
    y[source] = (source % 7 - 3) / 11.0;
}
detail::ApplyPSFForward<1>(x, hx, width, height, cache);
detail::ApplyPSFTranspose<1>(y, hty, width, height, cache);
for (int i = 0; i < pixels; ++i)
{
    double expectedH = 0, expectedHT = 0;
    for (int j = 0; j < pixels; ++j)
    {
        expectedH += matrix[i * pixels + j] * x[j];
        expectedHT += matrix[j * pixels + i] * y[j];
    }
    EXPECT_NEAR(expectedH, hx[i], 1e-12);
    EXPECT_NEAR(expectedHT, hty[i], 1e-12);
}
END_TEST

BEGIN_TEST(ParallelRestorationPreservesPixelsAcrossFormats)
auto gray = MakeSpatialPSFImage();
for (PixelFormat format : {PixelFormat::Gray8, PixelFormat::Gray16, PixelFormat::RGB24, PixelFormat::RGB48})
{
    auto image = IBitmap::Create(145, 83, format);
    for (uint32_t y = 0; y < 83; ++y)
        for (uint32_t x = 0; x < 145; ++x)
            for (uint32_t c = 0; c < ChannelCount(format); ++c)
                image->SetChannel(x, y, c, uint32_t(gray->GetChannel(x % 96, y, 0) * (0.8 + 0.1 * c) / (BytesPerChannel(format) == 1 ? 64 : 1)));
    DeconvTransform::Settings settings;
    settings._iterations = 2;
    ClearDeconvPSFReuseCache();
    IBitmapPtr serial;
    {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 1);
        serial = DeconvTransform::ApplyTransform(image, settings);
    }
    ClearDeconvPSFReuseCache();
    auto parallel = DeconvTransform::ApplyTransform(image, settings);
    EXPECT_TRUE(BitmapsAreEqual(serial, parallel));
}
ClearDeconvPSFReuseCache();
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END

#ifdef ACMB_DECONV_TEST_MAIN
int main() { return acmb::tests::TestRunner::RunSuite("DeconvTransform") ? 0 : 1; }
#endif
