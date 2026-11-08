#include "../Tests/test.h"
#include "../GUI/SkyGroundSelection.h"
#include <limits>

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(SkyGroundSelection)
BEGIN_TEST(HorizonInterpolationAndEdgeExtension)
    acmb::gui::SkyGroundSelection s;
    s.points = {{0.2f, 0.3f}, {0.8f, 0.7f}};
    EXPECT_TRUE(std::abs(s.Height(0.5f) - 0.5f) < 0.0001f);
    EXPECT_TRUE(s.Height(0) == 0.3f && s.Height(1) == 0.7f);
END_TEST
BEGIN_TEST(FeatherUsesSourcePixels)
    acmb::gui::SkyGroundSelection s;
    s.featherWidth = 100;
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.45f, 1000) == 1);
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.55f, 1000) == 0);
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.5f, 1000) == 0.5f);
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.475f, 1000) > 0.5f);
    s.featherWidth = 0;
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.49f, 1000) == 1);
    EXPECT_TRUE(s.SkyWeight(0.5f, 0.51f, 1000) == 0);
END_TEST
BEGIN_TEST(FeatherPositionAnchorsTransitionToHorizon)
    acmb::gui::SkyGroundSelection s;
    s.featherWidth = 100;
    s.featherFrom = acmb::gui::FeatherFrom::Top;
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.5f, 1000), 1.0f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.55f, 1000), 0.5f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.6f, 1000), 0.0f, 0.0001f);
    s.featherFrom = acmb::gui::FeatherFrom::Bottom;
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.4f, 1000), 1.0f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.45f, 1000), 0.5f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.5f, 1000), 0.0f, 0.0001f);
    s.featherFrom = acmb::gui::FeatherFrom::Center;
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.45f, 1000), 1.0f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.5f, 1000), 0.5f, 0.0001f);
    EXPECT_NEAR(s.SkyWeight(0.5f, 0.55f, 1000), 0.0f, 0.0001f);
END_TEST
BEGIN_TEST(ZeroFeatherKeepsHardHorizonForEveryPosition)
    acmb::gui::SkyGroundSelection s;
    for (auto position : {acmb::gui::FeatherFrom::Top, acmb::gui::FeatherFrom::Center, acmb::gui::FeatherFrom::Bottom}) {
        s.featherFrom = position;
        EXPECT_EQ(s.SkyWeight(0.5f, 0.49f, 1000), 1.0f);
        EXPECT_EQ(s.SkyWeight(0.5f, 0.51f, 1000), 0.0f);
    }
END_TEST
BEGIN_TEST(PointsCannotCrossOrShareX)
    acmb::gui::SkyGroundSelection s;
    EXPECT_TRUE(s.Add({0.5f, 0.6f}) == 1);
    EXPECT_TRUE(s.Add({0.5f, 0.2f}) == -1);
    s.Move(1, {2, -1});
    EXPECT_TRUE(s.Valid());
    EXPECT_TRUE(s.points[1].x < s.points[2].x && s.points[1].y == 0);
    s.Move(1, {-2, 2});
    EXPECT_TRUE(s.Valid());
    EXPECT_TRUE(s.points[1].x > s.points[0].x && s.points[1].y == 1);
END_TEST
BEGIN_TEST(InvalidSavedSelectionsAreRejected)
    acmb::gui::SkyGroundSelection s;
    s.points[1].x = 0;
    EXPECT_TRUE(!s.Valid());
    s = {};
    s.points[0].y = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(!s.Valid());
    s = {};
    s.featherFrom = acmb::gui::FeatherFrom(99);
    EXPECT_TRUE(!s.Valid());
END_TEST
END_SUITE
ACMB_TESTS_NAMESPACE_END
