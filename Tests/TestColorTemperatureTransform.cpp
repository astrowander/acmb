#include "test.h"
#include "../Transforms/ColorTemperatureTransform.h"

#include <limits>

ACMB_TESTS_NAMESPACE_BEGIN

namespace
{
    IBitmapPtr MakeGrayRgbBitmap( PixelFormat pixelFormat, uint32_t midtone, uint32_t white )
    {
        auto pBitmap = IBitmap::Create( 3, 1, pixelFormat );
        for ( uint32_t channel = 0; channel < 3; ++channel )
        {
            pBitmap->SetChannel( 0, 0, channel, midtone );
            pBitmap->SetChannel( 1, 0, channel, white );
            pBitmap->SetChannel( 2, 0, channel, 0 );
        }
        return pBitmap;
    }
}

BEGIN_SUITE( ColorTemperatureTransform )

BEGIN_TEST( TestWarmsRGB24 )
auto pSrc = MakeGrayRgbBitmap( PixelFormat::RGB24, 128, 255 );
auto pDst = ColorTemperatureTransform::ApplyColorTemperature( pSrc, 3500.0f );

EXPECT_TRUE( pDst->GetPixelFormat() == PixelFormat::RGB24 );
EXPECT_EQ( pDst->GetWidth(), 3u );
EXPECT_EQ( pDst->GetHeight(), 1u );
EXPECT_EQ( pDst->GetChannel( 0, 0, 0 ), 128u );
EXPECT_TRUE( pDst->GetChannel( 0, 0, 0 ) > pDst->GetChannel( 0, 0, 1 ) );
EXPECT_TRUE( pDst->GetChannel( 0, 0, 1 ) > pDst->GetChannel( 0, 0, 2 ) );
for ( uint32_t channel = 0; channel < 3; ++channel )
{
    EXPECT_EQ( pDst->GetChannel( 2, 0, channel ), 0u );
    EXPECT_EQ( pSrc->GetChannel( 0, 0, channel ), 128u );
}
END_TEST

BEGIN_TEST( TestCoolsRGB48AndClampsHighlights )
auto pSrc = MakeGrayRgbBitmap( PixelFormat::RGB48, 32768, 65535 );
auto pTransform = ColorTemperatureTransform::Create( PixelFormat::RGB48, 12000.0f );
auto pDst = pTransform->ProcessBitmap( pSrc );

EXPECT_TRUE( pDst->GetPixelFormat() == PixelFormat::RGB48 );
EXPECT_TRUE( pDst->GetChannel( 0, 0, 0 ) < 32768u );
EXPECT_TRUE( pDst->GetChannel( 0, 0, 2 ) > 32768u );
EXPECT_EQ( pDst->GetChannel( 1, 0, 2 ), 65535u );
END_TEST

BEGIN_TEST( TestNeutralPreservesEveryChannel )
for ( auto pixelFormat : { PixelFormat::RGB24, PixelFormat::RGB48 } )
{
    auto pSrc = IBitmap::Create( 1, 1, pixelFormat );
    pSrc->SetChannel( 0, 0, 0, 10 );
    pSrc->SetChannel( 0, 0, 1, 79 );
    pSrc->SetChannel( 0, 0, 2, 253 );
    auto pDst = ColorTemperatureTransform::ApplyColorTemperature( pSrc, 6500.0f );

    EXPECT_EQ( pDst->GetChannel( 0, 0, 0 ), 10u );
    EXPECT_EQ( pDst->GetChannel( 0, 0, 1 ), 79u );
    EXPECT_EQ( pDst->GetChannel( 0, 0, 2 ), 253u );
}
END_TEST

BEGIN_TEST( TestTemperatureRange )
for ( float temperature : { 1000.0f, 40000.0f } )
{
    auto apply = [temperature]
    {
        ColorTemperatureTransform::ApplyColorTemperature( MakeGrayRgbBitmap( PixelFormat::RGB24, 128, 255 ), temperature );
    };
    ASSERT_NO_THROW( apply );
}

for ( float temperature : { 999.0f, 40001.0f, std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN() } )
{
    auto create = [temperature] { ColorTemperatureTransform::Create( PixelFormat::RGB24, temperature ); };
    ASSERT_THROWS( create, std::invalid_argument );
}
END_TEST

BEGIN_TEST( TestInvalidSources )
auto nullSource = [] { ColorTemperatureTransform::ApplyColorTemperature( nullptr, 3500.0f ); };
ASSERT_THROWS( nullSource, std::invalid_argument );

auto grayscale = [] { ColorTemperatureTransform::Create( PixelFormat::Gray8, 3500.0f ); };
ASSERT_THROWS( grayscale, std::invalid_argument );

auto pTransform = ColorTemperatureTransform::Create( PixelFormat::RGB24, 3500.0f );
auto wrongFormat = [&] { pTransform->ProcessBitmap( IBitmap::Create( 1, 1, PixelFormat::RGB48 ) ); };
ASSERT_THROWS( wrongFormat, std::invalid_argument );
END_TEST

END_SUITE

ACMB_TESTS_NAMESPACE_END
