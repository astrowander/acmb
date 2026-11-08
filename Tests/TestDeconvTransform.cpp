#include "test.h"
#include "testtools.h"
#include "../Transforms/DeconvTransform.h"
#include "../Transforms/DeconvPSF.h"
#include <random>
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
    const auto kernel = MakePSF(CalcKernelSize(parameters->sigma, parameters->L),
                               parameters->L, parameters->sigma, parameters->theta);
    return CheckPSFCovariance(kernel, expected, tolerance);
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
auto mid = DeconvTransform::Interpolate(a, b, 0.5);
EXPECT_TRUE(mid._thresholdPercents == 15 && mid._minStarSize == 7 && mid._maxStarSize == 30 && mid._iterations == 10 && mid._intensity == 0.5);
EXPECT_TRUE((mid._background == std::array<double, 3>{200, 300, 400}));
auto end = DeconvTransform::Interpolate(a, b, 1);
EXPECT_TRUE(end._background == b._background);
EXPECT_TRUE(end._thresholdPercents == b._thresholdPercents && end._minStarSize == b._minStarSize && end._maxStarSize == b._maxStarSize && end._iterations == b._iterations && end._intensity == b._intensity);
END_TEST

BEGIN_TEST(Validation)
for (int field = 0; field < 9; ++field)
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
        double truth = 1000 + 120 * std::exp(-r2 / 32.0);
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

END_SUITE
ACMB_TESTS_NAMESPACE_END

#ifdef ACMB_DECONV_TEST_MAIN
int main() { return acmb::tests::TestRunner::RunSuite("DeconvTransform") ? 0 : 1; }
#endif
