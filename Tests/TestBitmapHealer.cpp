#include "test.h"
#include "testtools.h"
#include "../Transforms/BitmapHealer.h"
#include "../Transforms/CropTransform.h"
#include "../Transforms/converter.h"

ACMB_TESTS_NAMESPACE_BEGIN

#define TEST_PIXEL_FORMAT( fmt ) \
BEGIN_TEST ( Test##fmt ) \
auto pSrcBitmap = Converter::Convert( IBitmap::Create( GetPathToTestFile( "JPEG/large.jpg" ) ), PixelFormat::fmt ); \
const BitmapHealer::Patch patch{ .from = { 100, 100 }, .to = { 300, 100 }, .radius = 80, .gamma = 1.0f }; \
auto pDstBitmap = BitmapHealer::ApplyTransform( pSrcBitmap, { patch } ); \
EXPECT_EQ( pSrcBitmap->GetWidth(), pDstBitmap->GetWidth() ); \
EXPECT_EQ( pSrcBitmap->GetHeight(), pDstBitmap->GetHeight() ); \
EXPECT_TRUE( pDstBitmap->GetPixelFormat() == PixelFormat::fmt ); \
for ( uint32_t channel = 0; channel < ChannelCount( PixelFormat::fmt ); ++channel ) \
{ \
    const auto sourceCenter = pSrcBitmap->GetChannel( patch.from.x, patch.from.y, channel ); \
    const auto destinationCenter = pSrcBitmap->GetChannel( patch.to.x, patch.to.y, channel ); \
    EXPECT_TRUE( sourceCenter != destinationCenter ); \
    EXPECT_EQ( sourceCenter, pDstBitmap->GetChannel( patch.to.x, patch.to.y, channel ) ); \
    const auto halfway = patch.radius / 2; \
    const auto sourceHalfway = pSrcBitmap->GetChannel( patch.from.x + halfway, patch.from.y, channel ); \
    const auto destinationHalfway = pSrcBitmap->GetChannel( patch.to.x + halfway, patch.to.y, channel ); \
    const auto blended = ( sourceHalfway + destinationHalfway + 1 ) / 2; \
    EXPECT_EQ( blended, pDstBitmap->GetChannel( patch.to.x + halfway, patch.to.y, channel ) ); \
    const auto edgeX = patch.to.x + patch.radius; \
    EXPECT_EQ( pSrcBitmap->GetChannel( edgeX, patch.to.y, channel ), pDstBitmap->GetChannel( edgeX, patch.to.y, channel ) ); \
} \
END_TEST

BEGIN_SUITE( BitmapHealer )

TEST_PIXEL_FORMAT( RGB24 )
TEST_PIXEL_FORMAT( RGB48 )
TEST_PIXEL_FORMAT( Gray8 )
TEST_PIXEL_FORMAT( Gray16 )

BEGIN_TEST( TestTransparency )

auto pSrcBitmap = IBitmap::Create( 500, 500, IColor::MakeRGB24( NamedColor32::White ) );
pSrcBitmap = CropTransform::CropAndFill( pSrcBitmap, { -250, 0, 500, 500 }, IColor::MakeRGB24( NamedColor32::Blue ) );
std::vector <BitmapHealer::Patch > patches = { {.from = { 350, 250 }, .to = { 150, 250 }, .radius = 25, .gamma = 1.0f } };
pSrcBitmap = BitmapHealer::ApplyTransform( pSrcBitmap, patches );
EXPECT_TRUE( BitmapsAreEqual( GetPathToPattern( "BitmapHealer/TestTransparency.ppm" ), pSrcBitmap ) );

END_TEST

END_SUITE

ACMB_TESTS_NAMESPACE_END
