#include "test.h"
#include "../GUI/RegionalProcessing.h"
#include "../GUI/RegionalStacker.h"
#include "../GUI/SkyGroundMask.h"

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(RegionalProcessing)
BEGIN_TEST(StackerProbeUsesSizeLimitsAndMask)
    auto image = IBitmap::Create(40, 40, PixelFormat::Gray8);
    auto mask = IBitmap::Create(40, 40, PixelFormat::Gray16);
    for (uint32_t y = 0; y < 40; ++y)
        for (uint32_t x = 0; x < 40; ++x)
        {
            image->SetChannel(x, y, 0, 20);
            mask->SetChannel(x, y, 0, y < 20 ? 65535 : 0);
        }

    for (uint32_t y = 0; y < 7; ++y)
        for (uint32_t x = 0; x < 7; ++x)
        {
            if (x < 5 && y < 5)
                image->SetChannel(8 + x, 8 + y, 0, 180);
            image->SetChannel(25 + x, 25 + y, 0, 180);
        }

    gui::RegionalStackSettings settings;
    const gui::PipelineFrame unmasked{image, nullptr};
    const gui::PipelineFrame masked{image, mask};
    EXPECT_EQ(gui::FindStackerStars(unmasked, settings, false).size(), 2u);
    EXPECT_EQ(gui::FindStackerStars(masked, settings, false).size(), 1u);
    EXPECT_EQ(gui::FindStackerStars(masked, settings, true).size(), 1u);
    const Rect groundArea{20, 20, 20, 20};
    EXPECT_EQ(gui::FindStackerStars(unmasked, settings, false, groundArea).size(), 1u);
    EXPECT_TRUE(gui::FindStackerStars(masked, settings, false, groundArea).empty());
    const auto groundStars = gui::FindStackerStars(masked, settings, true, groundArea);
    EXPECT_EQ(groundStars.size(), 1u);
    if (groundStars.size() == 1)
    {
        EXPECT_NEAR(groundStars[0].center.x, 28.0, 0.001);
        EXPECT_NEAR(groundStars[0].center.y, 28.0, 0.001);
    }
    settings.maxStarSize = 6;
    EXPECT_TRUE(gui::FindStackerStars(masked, settings, true).empty());
    settings.maxStarSize = 7;
    settings.minStarSize = 6;
    EXPECT_TRUE(gui::FindStackerStars(masked, settings, false).empty());
END_TEST

BEGIN_TEST(BlendUsesBothSettingsAndFeatherWithoutMutatingInputs)
    auto sky=IBitmap::Create(3,1,PixelFormat::RGB48);
    auto ground=IBitmap::Create(3,1,PixelFormat::RGB48);
    auto mask=IBitmap::Create(3,1,PixelFormat::Gray16);
    const uint32_t weights[]{65535,32768,0};
    for(uint32_t x=0;x<3;++x) {
        mask->SetChannel(x,0,0,weights[x]);
        for(uint32_t c=0;c<3;++c) { sky->SetChannel(x,0,c,60000); ground->SetChannel(x,0,c,10000); }
    }
    auto blended=gui::BlendRegionalResults(sky,ground,mask);
    EXPECT_EQ(blended->GetChannel(0,0,0),60000);
    EXPECT_NEAR(blended->GetChannel(1,0,1),35000,1);
    EXPECT_EQ(blended->GetChannel(2,0,2),10000);
    EXPECT_EQ(sky->GetChannel(2,0,2),60000);
    EXPECT_EQ(ground->GetChannel(0,0,0),10000);
END_TEST
BEGIN_TEST(InPlaceTransformsReceiveIndependentInputCopies)
    auto image=IBitmap::Create(2,2,PixelFormat::Gray8);
    for(uint32_t y=0;y<2;++y) for(uint32_t x=0;x<2;++x) image->SetChannel(x,y,0,10);
    auto mask=gui::RasterizeSkyGroundMask({},2,2,2);
    const auto modify=[](IBitmapPtr bitmap,int delta) {
        for(uint32_t y=0;y<2;++y) for(uint32_t x=0;x<2;++x)
            bitmap->SetChannel(x,y,0,bitmap->GetChannel(x,y,0)+delta);
        return bitmap;
    };
    auto output=gui::ApplyRegionalTransform({image,mask},
        [&](IBitmapPtr b){return modify(b,20);},[&](IBitmapPtr b){return modify(b,50);});
    EXPECT_EQ(output.bitmap->GetChannel(0,0,0),30);
    EXPECT_EQ(output.bitmap->GetChannel(0,1,0),60);
    EXPECT_EQ(image->GetChannel(0,0,0),10);
    EXPECT_TRUE(output.skyMask==mask);
END_TEST
BEGIN_TEST(RegionalMedianDoesNotSampleOppositeSide)
    auto image=IBitmap::Create(5,5,PixelFormat::Gray8);
    auto mask=IBitmap::Create(5,5,PixelFormat::Gray16);
    for(uint32_t y=0;y<5;++y)
        for(uint32_t x=0;x<5;++x) { image->SetChannel(x,y,0,x<2?10:240); mask->SetChannel(x,y,0,x<2?65535:0); }
    auto sky=gui::MedianBlurRegion(image,mask,2,false);
    auto ground=gui::MedianBlurRegion(image,mask,2,true);
    auto output=gui::BlendRegionalResults(sky,ground,mask);
    EXPECT_EQ(output->GetChannel(1,2,0),10);
    EXPECT_EQ(output->GetChannel(2,2,0),240);
    auto unchanged=gui::MedianBlurRegion(image,mask,0,false);
    EXPECT_EQ(unchanged->GetChannel(1,2,0),10);
END_TEST
BEGIN_TEST(AutoLevelsUsesSelectedRegionAndHandlesConstantAreas)
    auto image=IBitmap::Create(6,4,PixelFormat::Gray8);
    auto mask=IBitmap::Create(6,4,PixelFormat::Gray16);
    for(uint32_t y=0;y<4;++y)
        for(uint32_t x=0;x<6;++x) {
            image->SetChannel(x,y,0,y<2?50+20*x:200+5*x);
            mask->SetChannel(x,y,0,y<2?65535:0);
        }
    auto sky=gui::AutoLevelsForRegion(image,mask,false,false);
    auto ground=gui::AutoLevelsForRegion(image,mask,true,false);
    EXPECT_NEAR(sky.levels[0].min,50/255.0f,0.0001f);
    EXPECT_NEAR(sky.levels[0].max,150/255.0f,0.0001f);
    EXPECT_NEAR(ground.levels[0].min,200/255.0f,0.0001f);
    EXPECT_NEAR(ground.levels[0].max,225/255.0f,0.0001f);
    for(uint32_t y=0;y<2;++y) for(uint32_t x=0;x<6;++x) image->SetChannel(x,y,0,100);
    auto constant=gui::AutoLevelsForRegion(image,mask,false,false);
    EXPECT_TRUE(std::isfinite(constant.levels[0].gamma));
    EXPECT_EQ(constant.levels[0].min,0.0f);
    EXPECT_EQ(constant.levels[0].max,1.0f);
END_TEST
BEGIN_TEST(StackUsesIndependentModesAndRetainsReferenceMask)
    auto mask=gui::RasterizeSkyGroundMask({},8,8,8);
    auto first=IBitmap::Create(8,8,PixelFormat::Gray16);
    auto second=IBitmap::Create(8,8,PixelFormat::Gray16);
    for(uint32_t y=0;y<8;++y) for(uint32_t x=0;x<8;++x) {
        first->SetChannel(x,y,0,y<4?100:50); second->SetChannel(x,y,0,y<4?200:80);
    }
    std::vector<gui::PipelineFrame> frames{{first,mask},{second,mask}};
    auto result=gui::StackRegionalFrames(2,[&](size_t i){return frames[i];},
        {StackMode::LightNoAlign,25},{StackMode::StarTrails,25});
    EXPECT_EQ(result.bitmap->GetChannel(2,1,0),150);
    EXPECT_EQ(result.bitmap->GetChannel(2,6,0),80);
    EXPECT_TRUE(result.skyMask==mask);
    auto swapped=gui::StackRegionalFrames(2,[&](size_t i){return frames[i];},
        {StackMode::StarTrails,25},{StackMode::LightNoAlign,25});
    EXPECT_EQ(swapped.bitmap->GetChannel(2,1,0),200);
    EXPECT_EQ(swapped.bitmap->GetChannel(2,6,0),65);
END_TEST
BEGIN_TEST(FeatheredStackNormalizesCoverageInsteadOfAddingBlack)
    gui::SkyGroundSelection selection; selection.featherWidth=8;
    auto mask=gui::RasterizeSkyGroundMask(selection,8,8,8);
    auto image=IBitmap::Create(8,8,PixelFormat::RGB24);
    for(uint32_t y=0;y<8;++y) for(uint32_t x=0;x<8;++x) for(uint32_t c=0;c<3;++c) image->SetChannel(x,y,c,123);
    auto result=gui::StackRegionalFrames(3,[&](size_t){return gui::PipelineFrame{image,mask};},
        {StackMode::LightNoAlign,25},{StackMode::LightNoAlign,25});
    for(uint32_t y=0;y<8;++y) { EXPECT_EQ(result.bitmap->GetChannel(3,y,0),123); }
END_TEST
BEGIN_TEST(SingleFrameAndCanceledStacks)
    auto image=IBitmap::Create(8,8,PixelFormat::Gray8);
    auto mask=gui::RasterizeSkyGroundMask({},8,8,8);
    auto one=gui::StackRegionalFrames(1,[&](size_t){return gui::PipelineFrame{image,mask};},{},{});
    EXPECT_TRUE(one.bitmap==image && one.skyMask==mask);
    auto canceled=[&] {gui::StackRegionalFrames(2,[&](size_t){return gui::PipelineFrame{image,mask};},
        {StackMode::LightNoAlign,25},{StackMode::LightNoAlign,25},[]{return true;});};
    ASSERT_THROWS(canceled,std::runtime_error);
    auto missing=[&] {gui::StackRegionalFrames(2,[&](size_t i){return gui::PipelineFrame{image,i?nullptr:mask};},
        {StackMode::LightNoAlign,25},{StackMode::LightNoAlign,25});};
    ASSERT_THROWS(missing,std::invalid_argument);
END_TEST
BEGIN_TEST(AlignedSkyAndStationaryGroundUseIndependentCoordinates)
    const auto run=[&](StackMode mode) {
        auto first=IBitmap::Create(128,128,PixelFormat::Gray16);
        auto second=IBitmap::Create(128,128,PixelFormat::Gray16);
        for(uint32_t y=0;y<128;++y) for(uint32_t x=0;x<128;++x) {
            first->SetChannel(x,y,0,100);second->SetChannel(x,y,0,100);
        }
        const std::array<std::pair<int,int>,5> stars{{{15,15},{50,18},{30,43},{92,38},{68,52}}};
        for(const auto& star:stars) for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) {
            first->SetChannel(star.first+dx,star.second+dy,0,50000);
            second->SetChannel(star.first+dx+4,star.second+dy+2,0,50000);
        }
        first->SetChannel(30,90,0,2000);second->SetChannel(30,90,0,8000);
        auto unmatched=IBitmap::Create(128,128,PixelFormat::Gray16);
        unmatched->SetChannel(30,90,0,50000);
        auto mask=gui::RasterizeSkyGroundMask({},128,128,128);
        std::vector<gui::PipelineFrame> frames{{first,mask},{unmatched,mask},{second,mask}};
        auto result=gui::StackRegionalFrames(frames.size(),[&](size_t i){return frames[i];},
            {mode,25},{StackMode::LightNoAlign,25});
        EXPECT_NEAR(result.bitmap->GetChannel(15,15,0),50000,2);
        EXPECT_EQ(result.bitmap->GetChannel(30,90,0),5000);
    };
    run(StackMode::Simple);
    run(StackMode::Light);
END_TEST
END_SUITE
ACMB_TESTS_NAMESPACE_END
