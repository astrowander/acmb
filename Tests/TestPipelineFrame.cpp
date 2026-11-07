#include "test.h"
#include "../GUI/SkyGroundMask.h"
#include "../GUI/PipelineFrameGeometry.h"
#include "../Transforms/CropTransform.h"
#include "../Transforms/ResizeTransform.h"
#include "../Transforms/WarpTransform.h"
#include "../Transforms/CenterObjectTransform.h"
#include "../Transforms/SaturationTransform.h"

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(PipelineFrame)
BEGIN_TEST(RasterMaskCoversSkyGroundAndFeather)
    gui::SkyGroundSelection selection;
    selection.points = {{0.2f, 0.3f}, {0.8f, 0.7f}};
    selection.featherWidth = 20;
    auto mask = gui::RasterizeSkyGroundMask(selection, 31, 101, 100);
    EXPECT_EQ(mask->GetPixelFormat(), PixelFormat::Gray16);
    EXPECT_EQ(mask->GetChannel(0, 0, 0), 65535);
    EXPECT_EQ(mask->GetChannel(30, 100, 0), 0);
    EXPECT_NEAR(mask->GetChannel(15, 50, 0), 32768, 1);
    // Horizontal extension at both edges.
    EXPECT_EQ(mask->GetChannel(0, 19, 0), 65535);
    EXPECT_EQ(mask->GetChannel(30, 81, 0), 0);
END_TEST
BEGIN_TEST(PreviewAndExportAgreeAtMatchingPixelCenters)
    gui::SkyGroundSelection selection;
    selection.featherWidth = 100;
    auto preview = gui::RasterizeSkyGroundMask(selection, 7, 11, 99);
    auto full = gui::RasterizeSkyGroundMask(selection, 21, 99, 99);
    for (uint32_t y = 0; y < 11; ++y)
        for (uint32_t x = 0; x < 7; ++x) {
            EXPECT_NEAR(preview->GetChannel(x, y, 0), full->GetChannel(x * 3 + 1, y * 9 + 4, 0), 2);
        }
END_TEST
BEGIN_TEST(CacheTracksSelectionResolutionAndSourceHeight)
    gui::SkyGroundMaskCache cache;
    gui::SkyGroundSelection selection;
    selection.featherWidth = 50;
    auto a = cache.Get(selection, 8, 8, 80);
    EXPECT_TRUE(a == cache.Get(selection, 8, 8, 80));
    auto full = cache.Get(selection, 80, 80, 80);
    EXPECT_TRUE(a == cache.Get(selection, 8, 8, 80));
    auto b = cache.Get(selection, 8, 8, 160);
    EXPECT_TRUE(b != a);
    selection.points[0].y = 0.2f;
    EXPECT_TRUE(b != cache.Get(selection, 8, 8, 160));
    auto canceled = [&] { cache.Get(selection, 8, 8, 160, [] { return true; }); };
    ASSERT_THROWS(canceled, std::runtime_error);
END_TEST
BEGIN_TEST(FeatherPositionsMatchPreviewExportAndInvalidateCache)
    gui::SkyGroundSelection selection;
    selection.featherWidth = 40;
    gui::SkyGroundMaskCache cache;
    gui::RegionMask previous;
    for (auto position : {gui::FeatherFrom::Top, gui::FeatherFrom::Center, gui::FeatherFrom::Bottom}) {
        selection.featherFrom = position;
        auto preview = cache.Get(selection, 7, 11, 99);
        auto full = gui::RasterizeSkyGroundMask(selection, 21, 99, 99);
        EXPECT_TRUE(previous != preview);
        EXPECT_TRUE(preview == cache.Get(selection, 7, 11, 99));
        for (uint32_t y = 0; y < 11; ++y) {
            EXPECT_NEAR(double(preview->GetChannel(3,y,0)), double(full->GetChannel(10,y*9+4,0)), 2.0);
            EXPECT_NEAR(double(preview->GetChannel(3,y,0)), double(std::lround(65535 * selection.SkyWeight(0.5f,(y+0.5f)/11,99))), 2.0);
        }
        const auto lineWeight = preview->GetChannel(3,5,0);
        if (position == gui::FeatherFrom::Top) { EXPECT_EQ(lineWeight,65535); }
        if (position == gui::FeatherFrom::Center) { EXPECT_NEAR(lineWeight,32768,1); }
        if (position == gui::FeatherFrom::Bottom) { EXPECT_EQ(lineWeight,0); }
        previous = preview;
    }
END_TEST
BEGIN_TEST(PhotometricChangesShareMaskAndCloneOnlyImage)
    auto image = IBitmap::Create(16, 16, PixelFormat::RGB24);
    const auto camera = std::make_shared<CameraSettings>();
    image->SetCameraSettings(camera);
    gui::PipelineFrame frame{image, gui::RasterizeSkyGroundMask({}, 16, 16, 16)};
    auto output = frame.WithBitmap(SaturationTransform::Saturate(image, 1.5f));
    EXPECT_TRUE(output.skyMask == frame.skyMask);
    auto clone = frame.CloneImage();
    EXPECT_TRUE(clone.bitmap != image && clone.skyMask == frame.skyMask);
    EXPECT_TRUE(clone.bitmap->GetCameraSettings() == camera);
    auto mismatched = [&] { frame.WithBitmap(IBitmap::Create(8, 8, PixelFormat::Gray8)); };
    ASSERT_THROWS(mismatched, std::invalid_argument);
    EXPECT_TRUE(!frame.WithBitmap(nullptr).skyMask);
END_TEST
BEGIN_TEST(CropAndResizeKeepMaskRegisteredAndInputImmutable)
    auto mask = gui::RasterizeSkyGroundMask({}, 16, 16, 16);
    gui::PipelineFrame source{mask->Clone(), mask};
    auto cropped = gui::TransformFrameGeometry(source, [](IBitmapPtr b) {
        return CropTransform::Crop(b, {2, 4, 12, 10});
    });
    EXPECT_EQ(cropped.skyMask->GetChannel(0, 0, 0), mask->GetChannel(2, 4, 0));
    EXPECT_EQ(cropped.skyMask->GetChannel(11, 9, 0), mask->GetChannel(13, 13, 0));
    auto resized = gui::TransformFrameGeometry(cropped, [](IBitmapPtr b) {
        return ResizeTransform::Resize(b, {9, 7});
    });
    EXPECT_EQ(resized.skyMask->GetWidth(), 9);
    EXPECT_EQ(resized.skyMask->GetHeight(), 7);
    for (uint32_t y = 0; y < 7; ++y)
        for (uint32_t x = 0; x < 9; ++x) {
            EXPECT_EQ(resized.bitmap->GetChannel(x,y,0), resized.skyMask->GetChannel(x,y,0));
        }
    EXPECT_EQ(mask->GetWidth(), 16);
    EXPECT_EQ(mask->GetChannel(0, 0, 0), 65535);
    EXPECT_EQ(mask->GetChannel(0, 15, 0), 0);
END_TEST
BEGIN_TEST(WarpTransportsRasterInsteadOfRebuildingHorizon)
    gui::SkyGroundSelection selection;
    selection.points = {{0, 0.25f}, {1, 0.75f}};
    auto mask = gui::RasterizeSkyGroundMask(selection, 32, 32, 32);
    gui::PipelineFrame frame{mask->Clone(), mask};
    WarpTransform::Settings settings;
    for (auto& point : settings.controls) point.y += 0.15f;
    auto warped = gui::TransformFrameGeometry(frame, [&](IBitmapPtr b) {
        return WarpTransform::Warp(b, settings);
    });
    bool changed = false;
    for (uint32_t y = 0; y < 32; ++y)
        for (uint32_t x = 0; x < 32; ++x) {
            EXPECT_EQ(warped.bitmap->GetChannel(x,y,0), warped.skyMask->GetChannel(x,y,0));
            changed |= warped.skyMask->GetChannel(x,y,0) != mask->GetChannel(x,y,0);
        }
    EXPECT_TRUE(changed);
END_TEST
BEGIN_TEST(NoSelectionRemainsAbsentThroughGeometry)
    gui::PipelineFrame frame{IBitmap::Create(16,16,PixelFormat::Gray8), nullptr};
    auto output = gui::TransformFrameGeometry(frame, [](IBitmapPtr b) {
        return CropTransform::Crop(b, {2,2,8,8});
    });
    EXPECT_TRUE(!output.skyMask);
    EXPECT_EQ(output.bitmap->GetWidth(), 8);
END_TEST
BEGIN_TEST(CenteringExposesImageCropForMask)
    auto image = IBitmap::Create(32,32,PixelFormat::Gray16);
    image->SetChannel(22,20,0,65535);
    auto transform = CenterObjectTransform::Create(image, {{12,10}, 25});
    auto centered = transform->RunAndGetBitmap();
    const auto rect = transform->GetCropRect();
    EXPECT_EQ(rect.x, 16);
    EXPECT_EQ(rect.y, 15);
    auto mask = gui::RasterizeSkyGroundMask({},32,32,32);
    auto croppedMask = CropTransform::CropAndFill(mask->Clone(), rect, IColor::MakeGray16(uint16_t(0)));
    EXPECT_EQ(croppedMask->GetWidth(), centered->GetWidth());
    EXPECT_EQ(croppedMask->GetChannel(0,0,0), mask->GetChannel(16,15,0));
    EXPECT_EQ(croppedMask->GetChannel(0,1,0), mask->GetChannel(16,16,0));
END_TEST
END_SUITE
ACMB_TESTS_NAMESPACE_END
