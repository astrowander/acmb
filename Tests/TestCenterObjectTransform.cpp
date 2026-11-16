#include "test.h"
#include "testtools.h"
#include "../Transforms/CenterObjectTransform.h"
#include "../Transforms/CropTransform.h"
#include "../Transforms/converter.h"

ACMB_TESTS_NAMESPACE_BEGIN

static bool JupiterCropMatches( PixelFormat format, Rect expectedCrop, uint32_t background )
{
    auto source = Converter::Convert( IBitmap::Create( GetPathToTestFile( "TIFF/jupiter.tif" ) ), format );
    const auto actual = CenterObjectTransform::CenterObject(
        source, { .dstSize = { .width = expectedCrop.width, .height = expectedCrop.height }, .threshold = 25 } );
    const auto fill = IColor::Create( format, { background, background, background, background } );
    const auto expected = CropTransform::CropAndFill( source, expectedCrop, fill );
    return BitmapsAreEqual( expected, actual );
}

BEGIN_SUITE( CenterObjectTransform )

BEGIN_TEST( TestRGB48 )
EXPECT_TRUE( JupiterCropMatches( PixelFormat::RGB48, { -22, -35, 300, 300 }, 196 ) );
END_TEST

BEGIN_TEST( TestGray8 )
EXPECT_TRUE( JupiterCropMatches( PixelFormat::Gray8, { -22, -35, 300, 300 }, 0 ) );
END_TEST

BEGIN_TEST( TestGray16 )
EXPECT_TRUE( JupiterCropMatches( PixelFormat::Gray16, { -22, -35, 300, 300 }, 196 ) );
END_TEST

BEGIN_TEST( TestRGB24 )
EXPECT_TRUE( JupiterCropMatches( PixelFormat::RGB24, { -22, -35, 300, 300 }, 0 ) );
END_TEST

BEGIN_TEST( TestUnsupportedPixelFormat )
auto f = [] ()
{
    auto pSrcBitmap = IBitmap::Create( GetPathToTestFile( "AllFormats/IMG_8944.CR2" ) ); 
    CenterObjectTransform::CenterObject( pSrcBitmap, { .dstSize = {.width = 300, .height = 300}, .threshold = 25 } );
};
ASSERT_THROWS( f, std::runtime_error );
END_TEST

BEGIN_TEST( TestNegativeThreshold )
auto f = [] ()
{
    auto pSrcBitmap = IBitmap::Create( GetPathToTestFile( "TIFF/jupiter.tif" ) );
    CenterObjectTransform::CenterObject( pSrcBitmap, { .dstSize = {.width = 300, .height = 300}, .threshold = -1 } );
};
ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestTooLargeSize )
    EXPECT_TRUE( JupiterCropMatches( PixelFormat::RGB48, { -172, -85, 600, 400 }, 196 ) );
END_TEST

BEGIN_TEST( TestZeroSize )
    auto f = [] ()
    {
        auto pSrcBitmap = IBitmap::Create( GetPathToTestFile( "TIFF/jupiter.tif" ) );
        CenterObjectTransform::CenterObject( pSrcBitmap, { .dstSize = {.width = 0, .height = 0}, .threshold = 25 } );
    };
    ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestNullArg )
    auto f = [] ()
    {
        CenterObjectTransform::CenterObject( nullptr, { .dstSize = {.width = 300, .height = 300}, .threshold = 25 } );
    };
    ASSERT_THROWS( f, std::invalid_argument );
END_TEST

END_SUITE

ACMB_TESTS_NAMESPACE_END
