#include "test.h"
#include "testtools.h"
#include "../Transforms/DeflickerTransform.h"
#include "../Transforms/HistogramBuilder.h"
#include <algorithm>
#include <array>

ACMB_TESTS_NAMESPACE_BEGIN

BEGIN_SUITE( DeflickerTransform )

BEGIN_TEST( TestRGB48 )

std::vector<IBitmapPtr> bitmaps;
for ( const auto* fileName : { "IMG_8944.CR2", "IMG_8945.CR2", "IMG_8946.CR2" } )
    bitmaps.push_back( IBitmap::Create( GetPathToTestFile( std::string( "RAW/MilkyWayCR2/" ) + fileName ), PixelFormat::RGB48 ) );
DeflickerTransform::Settings settings{ .bitmaps = bitmaps, .iterations = 3 };

const auto getMedianRanges = [&settings]
{
    std::array<std::vector<uint32_t>, ChannelCount( PixelFormat::RGB48 )> medians;
    for ( const auto& bitmap : settings.bitmaps )
    {
        auto histogram = HistogramBuilder::Create( bitmap );
        histogram->BuildHistogram();
        for ( size_t channel = 0; channel < medians.size(); ++channel )
            medians[channel].push_back( histogram->GetChannelStatistics( channel ).median );
    }

    std::array<std::pair<uint32_t, uint32_t>, medians.size()> ranges;
    for ( size_t channel = 0; channel < medians.size(); ++channel )
    {
        const auto [min, max] = std::minmax_element( medians[channel].begin(), medians[channel].end() );
        ranges[channel] = { *min, *max };
    }
    return ranges;
};

const auto before = getMedianRanges();
DeflickerTransform::Deflicker( settings );
const auto after = getMedianRanges();
for ( size_t channel = 0; channel < before.size(); ++channel )
{
    const auto [minBefore, maxBefore] = before[channel];
    const auto [minAfter, maxAfter] = after[channel];
    EXPECT_TRUE( maxAfter - minAfter < maxBefore - minBefore );
    EXPECT_TRUE( minAfter + 1 >= minBefore );
    EXPECT_TRUE( maxAfter <= maxBefore + 1 );
}
END_TEST

END_SUITE

ACMB_TESTS_NAMESPACE_END
