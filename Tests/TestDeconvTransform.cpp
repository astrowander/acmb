#include "test.h"
#include "testtools.h"
#include "../Transforms/DeconvTransform.h"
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
auto full = DeconvTransform::ApplyTransform(image, settings);
settings._intensity = 0.5;
auto half = DeconvTransform::ApplyTransform(image, settings);
for (uint32_t y = 0; y < 64; ++y)
    for (uint32_t x = 0; x < 96; ++x)
        EXPECT_TRUE(half->GetChannel(x, y, 0) == uint32_t((image->GetChannel(x, y, 0) + full->GetChannel(x, y, 0)) / 2.0 + 0.5));
EXPECT_TRUE(full->GetChannel(0, 0, 0) == 1000);
END_TEST

BEGIN_TEST(SettingsInterpolation)
DeconvTransform::Settings a{10, 5, 25, 8, 0};
DeconvTransform::Settings b{20, 9, 35, 12, 1};
auto mid = DeconvTransform::Interpolate(a, b, 0.5);
EXPECT_TRUE(mid._thresholdPercents == 15 && mid._minStarSize == 7 && mid._maxStarSize == 30 && mid._iterations == 10 && mid._intensity == 0.5);
auto end = DeconvTransform::Interpolate(a, b, 1);
EXPECT_TRUE(end._thresholdPercents == b._thresholdPercents && end._minStarSize == b._minStarSize && end._maxStarSize == b._maxStarSize && end._iterations == b._iterations && end._intensity == b._intensity);
END_TEST

BEGIN_TEST(Validation)
for (int field = 0; field < 6; ++field)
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

END_SUITE
ACMB_TESTS_NAMESPACE_END

#ifdef ACMB_DECONV_TEST_MAIN
int main() { return acmb::tests::TestRunner::RunSuite("DeconvTransform") ? 0 : 1; }
#endif
