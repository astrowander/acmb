#include "test.h"
#include "testtools.h"
#include "../Registrator/registrator.h"
#include <cmath>

ACMB_TESTS_NAMESPACE_BEGIN

BEGIN_SUITE(Registrator)

BEGIN_TEST(RequiresSignificantStarShapedPeaks)
    auto image = IBitmap::Create(120, 80, PixelFormat::Gray8);
    for (int y = 0; y < 80; ++y)
        for (int x = 0; x < 120; ++x)
        {
            const int noise = (3 * x + 7 * y) % 5 - 2;
            const double brightDistance = (x - 65) * (x - 65) + (y - 40) * (y - 40);
            const double faintDistance = (x - 80) * (x - 80) + (y - 40) * (y - 40);
            const double diffuseDistance = (x - 24) * (x - 24) + (y - 25) * (y - 25);
            const double signal = 22 + noise + 145 * std::exp(-brightDistance / 8)
                + 6 * std::exp(-brightDistance / 288) + 24 * std::exp(-faintDistance / 4)
                + 4 * std::exp(-diffuseDistance / 200);
            image->SetChannel(x, y, 0, uint32_t(std::lround(signal)));
        }

    // These compact fluctuations pass the tile threshold and size limits.
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            image->SetChannel(24 + dx, 25 + dy, 0, 29);
            image->SetChannel(65 + dx, 55 + dy, 0, 29);
        }
    for (int y = 52; y < 70; ++y)
        for (int x = 100; x < 103; ++x)
            image->SetChannel(x, y, 0, 100);

    Registrator registrator(25, 3, 25);
    registrator.Registrate(image);
    const auto& stars = registrator.GetStars().at(0);
    EXPECT_EQ(stars.size(), 2u);
    EXPECT_TRUE(std::any_of(stars.begin(), stars.end(), [](const Star& star) {
        return star.rect.IsPointInside(Point{65, 40});
    }));
    EXPECT_TRUE(std::any_of(stars.begin(), stars.end(), [](const Star& star) {
        return star.rect.IsPointInside(Point{80, 40});
    }));
END_TEST

BEGIN_TEST(OversizedRegionsAreConsumedAcrossTileBoundaries)
    auto image = std::make_shared<Bitmap<PixelFormat::Gray8>>(1250, 40);
    std::fill(image->GetData().begin(), image->GetData().end(), 20);
    for (int y = 10; y < 15; ++y)
    {
        for (int x = 595; x < 605; ++x)
            image->SetChannel(x, y, 0, 100);
        for (int x = 1240; x < 1245; ++x)
            image->SetChannel(x, y, 0, 100);
    }
    // Two lobes touch diagonally below their top edges. Visiting the second
    // lobe from the first requires walking back up the image.
    for (int y = 10; y < 15; ++y)
        for (int x = 20; x < 25; ++x)
            image->SetChannel(x, y, 0, 100);
    for (int y = 11; y < 16; ++y)
        for (int x = 26; x < 31; ++x)
            image->SetChannel(x, y, 0, 100);
    image->SetChannel(25, 15, 0, 100);

    Registrator registrator(25, 5, 6);
    registrator.Registrate(image);
    const auto& stars = registrator.GetStars();
    EXPECT_TRUE(stars.at(0).empty());
    EXPECT_EQ(stars.at(1).size(), 1u);
    if (stars.at(1).size() == 1)
        EXPECT_EQ(stars.at(1).front().rect, (Rect{1240, 10, 5, 5}));
END_TEST

BEGIN_TEST(SelectedAreaLimitsThresholdAndStarPixels)
    auto image = std::make_shared<Bitmap<PixelFormat::Gray8>>(40, 40);
    std::fill(image->GetData().begin(), image->GetData().end(), 200);
    const Rect area{12, 14, 15, 15};
    for (int y = area.y; y < area.GetBottom(); ++y)
        for (int x = area.x; x < area.GetRight(); ++x)
            image->SetChannel(x, y, 0, x < 17 && y >= 18 && y < 23 ? 100 : 20);

    Registrator registrator(25);
    registrator.Registrate(image, area);
    const auto& stars = registrator.GetStars().at(0);
    EXPECT_EQ(stars.size(), 1u);
    if (stars.size() == 1)
    {
        EXPECT_EQ(stars[0].rect, (Rect{12, 18, 5, 5}));
        EXPECT_EQ(stars[0].pixelCount, 25u);
        EXPECT_NEAR(stars[0].center.x, 14.0, 0.001);
        EXPECT_NEAR(stars[0].center.y, 20.0, 0.001);
    }
END_TEST

BEGIN_TEST(BasicTest)

auto pRegistrator = std::make_unique<Registrator>(10);

pRegistrator->Registrate(IBitmap::Create(GetPathToTestFile("PPM/IMG_4030.ppm")));
auto stars = pRegistrator->GetStars()[0];

EXPECT_EQ(248, stars.size());
EXPECT_EQ(1.0, stars[0].luminance);
EXPECT_EQ(153, stars[0].pixelCount);
EXPECT_EQ((Rect{327, 229, 17, 20}), stars[0].rect);

END_TEST

BEGIN_TEST(RegistrateHugePhoto)
auto pRegistrator = std::make_unique<Registrator>(50);
pRegistrator->Registrate(IBitmap::Create(GetPathToTestFile("PPM/IMG_8970.ppm")));
auto stars = pRegistrator->GetStars()[0];

EXPECT_EQ(159, stars.size());
EXPECT_EQ(176, stars[2].pixelCount);
EXPECT_NEAR(0.815386, stars[2].luminance, 0.01);
EXPECT_EQ((Rect{78, 256, 20, 24}), stars[2].rect);
END_TEST

BEGIN_TEST(TestVertical)
auto pRegistrator = std::make_unique<Registrator>(40);
pRegistrator->Registrate(IBitmap::Create(GetPathToTestFile("PPM/vertical.ppm")));
auto stars = pRegistrator->GetStars()[0];

EXPECT_EQ(288, stars.size());
EXPECT_EQ(200, stars[1].pixelCount);
EXPECT_NEAR(0.724652, stars[1].luminance, 0.01);
EXPECT_EQ((Rect{45, 481, 22, 21}), stars[1].rect);
END_TEST

BEGIN_TEST(TestMultipleTiles)
auto pRegistrator = std::make_unique<Registrator>(25);
auto pBitmap = IBitmap::Create( GetPathToTestFile( "RAW/MilkyWayCR2/IMG_8944.CR2" ), PixelFormat::RGB48 );
pRegistrator->Registrate( pBitmap );
auto stars = pRegistrator->GetStars();
EXPECT_EQ(54, stars.size());

uint32_t sum = 0;
for (auto& tileStars : stars)
{
	sum += tileStars.size();
}
EXPECT_EQ(16710, sum);
END_TEST

BEGIN_TEST(Test1x1Bitmap)
auto pRegistrator = std::make_unique<Registrator>(25);
pRegistrator->Registrate(IBitmap::Create(1, 1, PixelFormat::RGB24));
	const auto& stars = pRegistrator->GetStars();
	EXPECT_EQ(size_t{1}, stars.size());
	if (!stars.empty())
		EXPECT_TRUE(stars.front().empty());
END_TEST

BEGIN_TEST(TestBlackBitmap)
	auto pRegistrator = std::make_unique<Registrator>(25);
	pRegistrator->Registrate(IBitmap::Create(100, 100, PixelFormat::RGB24));
	EXPECT_EQ(0, pRegistrator->GetStars()[0].size());
END_TEST

BEGIN_TEST(TestGrayscale)
auto pRegistrator = std::make_unique<Registrator>( 25 );
auto pBitmap = IBitmap::Create( GetPathToTestFile( "TIFF/m65.tif" ) );
auto pBitmapCopy = pBitmap->Clone();
pRegistrator->Registrate( pBitmap );
EXPECT_TRUE( BitmapsAreEqual( pBitmap, pBitmapCopy ) );
END_TEST

BEGIN_TEST( TestNullArgs )
auto f = []
{
	auto pRegistrator = std::make_unique<Registrator>( 25 );
	pRegistrator->Registrate( nullptr );
};
ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST(TestExpandLeftPreservesRightEdge)
Rect bounds{10, 20, 5, 7};
bounds.ExpandLeft(6);
EXPECT_EQ((Rect{6, 20, 9, 7}), bounds);
bounds.ExpandLeft(8);
EXPECT_EQ((Rect{6, 20, 9, 7}), bounds);
END_TEST

BEGIN_TEST(TestConsistentMomentWeightsAndVerticalAperture)
auto image = IBitmap::Create(48, 48, PixelFormat::Gray16);
for (uint32_t y = 0; y < 48; ++y)
    for (uint32_t x = 0; x < 48; ++x)
        image->SetChannel(x, y, 0, 1000);
for (uint32_t y = 23; y <= 25; ++y)
    for (uint32_t x = 23; x <= 25; ++x)
        image->SetChannel(x, y, 0, 1200);
// Both are below the detection threshold and contribute signed moment weights.
image->SetChannel(24, 28, 0, 1050);
image->SetChannel(24, 20, 0, 950);
Registrator detector(10, 3, 25);
detector.Registrate(image);
const auto& stars = detector.GetStars()[0];
EXPECT_EQ(size_t(1), stars.size());
if (stars.size() == 1)
{
    const auto& star = stars.front();
    const double offset = 400.0 / 1800.0;
    EXPECT_EQ((Rect{23, 23, 3, 3}), star.rect);
    EXPECT_NEAR(24.0, star.center.x, 1e-10);
    EXPECT_NEAR(24.0 + offset, star.center.y, 1e-10);
    EXPECT_NEAR(1200.0 / 1800.0, star.m.xx, 1e-10);
    EXPECT_NEAR(1200.0 / 1800.0 - offset * offset, star.m.yy, 1e-10);
    EXPECT_NEAR(0.0, star.m.xy, 1e-10);
}
END_TEST

BEGIN_TEST(TestRotatedGaussianMoments)
for (double angle : {0.0, 0.6, -0.6, 1.5707963267948966})
{
    auto image = IBitmap::Create(96, 96, PixelFormat::Gray16);
    const double ct = std::cos(angle), st = std::sin(angle);
    for (uint32_t y = 0; y < 96; ++y)
        for (uint32_t x = 0; x < 96; ++x)
        {
            const double dx = double(x) - 40.35, dy = double(y) - 43.6;
            const double u = dx * ct + dy * st, v = -dx * st + dy * ct;
            image->SetChannel(x, y, 0, uint32_t(1000 + 12000 * std::exp(-0.5 * (u * u / 9.0 + v * v / 2.25)) + 0.5));
        }
    Registrator detector(10, 3, 40);
    detector.Registrate(image);
    const auto& stars = detector.GetStars()[0];
    EXPECT_EQ(stars.size(), 1u);
    if (stars.size() == 1)
    {
        const auto& star = stars.front();
        EXPECT_NEAR(40.35, star.center.x, 0.005);
        EXPECT_NEAR(43.6, star.center.y, 0.005);
        EXPECT_NEAR(9 * ct * ct + 2.25 * st * st, star.m.xx, 0.02);
        EXPECT_NEAR(9 * st * st + 2.25 * ct * ct, star.m.yy, 0.02);
        EXPECT_NEAR((9 - 2.25) * ct * st, star.m.xy, 0.02);
    }
}
END_TEST

BEGIN_TEST(TestMomentApertureAtImageBorder)
auto image = IBitmap::Create(32, 32, PixelFormat::Gray8);
for (uint32_t y = 0; y < 32; ++y)
    for (uint32_t x = 0; x < 32; ++x)
        image->SetChannel(x, y, 0, 10);
for (uint32_t y = 0; y < 3; ++y)
    for (uint32_t x = 0; x < 3; ++x)
        image->SetChannel(x, y, 0, 30);
Registrator detector(10, 3, 25);
detector.Registrate(image);
const auto& stars = detector.GetStars()[0];
EXPECT_EQ(size_t(1), stars.size());
if (stars.size() == 1)
{
    EXPECT_NEAR(1.0, stars[0].center.x, 1e-10);
    EXPECT_NEAR(1.0, stars[0].center.y, 1e-10);
    EXPECT_NEAR(2.0 / 3.0, stars[0].m.xx, 1e-10);
    EXPECT_NEAR(2.0 / 3.0, stars[0].m.yy, 1e-10);
    EXPECT_NEAR(0.0, stars[0].m.xy, 1e-10);
}
END_TEST

BEGIN_TEST(TestInvalidSignedMomentsKeepDetection)
for (int scenario = 0; scenario < 3; ++scenario)
{
    auto image = IBitmap::Create(48, 48, PixelFormat::Gray16);
    for (uint32_t y = 0; y < 48; ++y)
        for (uint32_t x = 0; x < 48; ++x)
            image->SetChannel(x, y, 0, 1000);
    for (uint32_t y = 23; y <= 25; ++y)
        for (uint32_t x = 23; x <= 25; ++x)
            image->SetChannel(x, y, 0, 1200);
    if (scenario < 2)
    {
        // Zero or negative total flux in the measurement aperture.
        for (uint32_t y = 20; y <= 28; ++y)
            for (uint32_t x = 20; x <= 28; ++x)
                if (x < 23 || x > 25 || y < 23 || y > 25)
                    image->SetChannel(x, y, 0, scenario == 0 ? 975 : 974);
    }
    else
        // Positive flux but an indefinite covariance from a negative distant residual.
        image->SetChannel(28, 24, 0, 900);
    Registrator detector(10, 3, 25);
    detector.Registrate(image);
    const auto& stars = detector.GetStars()[0];
    EXPECT_EQ(size_t(1), stars.size());
    if (stars.size() == 1)
    {
        EXPECT_NEAR(24.0, stars.front().center.x, 1e-10);
        EXPECT_NEAR(24.0, stars.front().center.y, 1e-10);
        EXPECT_TRUE(stars.front().m == Star::MomentMatrix{});
    }
}
END_TEST

END_SUITE

ACMB_TESTS_NAMESPACE_END
