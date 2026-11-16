#include "test.h"
#include "testtools.h"
#include "../Codecs/Y4M/Y4MEncoder.h"
#include "../Codecs/Y4M/Y4MDecoder.h"
#include "../Transforms/converter.h"

#include <sstream>

ACMB_TESTS_NAMESPACE_BEGIN

BEGIN_SUITE( Y4MEncoder )

BEGIN_TEST( RoundTripsFramesAndWritesHeader )
    Y4MEncoder encoder;
    auto output = std::make_shared<std::stringstream>();
    encoder.Attach( output );
    encoder.SetFrameRate( 30 );

    std::vector<IBitmapPtr> frames;
    for ( int level : { 32, 160, 224, 80 } )
    {
        auto frame = std::make_shared<Bitmap<PixelFormat::YUV24>>( 8, 4 );
        for ( uint32_t y = 0; y < frame->GetHeight(); ++y )
        {
            for ( uint32_t x = 0; x < frame->GetWidth(); ++x )
            {
                frame->SetChannel( x, y, 0, level + x + y );
                frame->SetChannel( x, y, 1, x < 4 ? 96 : 128 );
                frame->SetChannel( x, y, 2, y < 2 ? 160 : 128 );
            }
        }
        encoder.WriteBitmap( frame );
        frames.push_back( frame );
    }
    encoder.Detach();

    auto input = std::make_shared<std::istringstream>( output->str() );
    std::string header;
    std::getline( *input, header );
    EXPECT_EQ( std::string( "YUV4MPEG2 W8 H4 F30:1 Ip A1:1 C420" ), header );

    Y4MDecoder decoder;
    decoder.Attach( input );
    EXPECT_EQ( frames.size(), decoder.GetFrameCount() );
    for ( uint32_t i = 0; i < frames.size(); ++i )
        EXPECT_TRUE( BitmapsAreEqual( frames[i], decoder.ReadBitmap( i ) ) );
END_TEST

BEGIN_TEST( TestUnsupportedPixelFormat )
    auto f = []
    {
        Y4MEncoder encoder;
        std::shared_ptr<std::stringstream> pStream( new std::stringstream );
        encoder.Attach( pStream );
        encoder.WriteBitmap( std::shared_ptr<Bitmap<PixelFormat::Gray8>>( new Bitmap<PixelFormat::Gray8>( 64, 64, IColor::MakeGray8( 255 ) ) ) );
    };

    ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestNullBitmap )
auto f = []
{
    Y4MEncoder encoder;
    std::shared_ptr<std::stringstream> pStream( new std::stringstream );
    encoder.Attach( pStream );
    encoder.WriteBitmap( nullptr );
};

ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestSizeMismatch )
auto f = []
{
    Y4MEncoder encoder;
    std::shared_ptr<std::stringstream> pStream( new std::stringstream );
    encoder.Attach( pStream );
    encoder.WriteBitmap( Converter::Convert( std::shared_ptr<Bitmap<PixelFormat::RGB24>>( new Bitmap<PixelFormat::RGB24>( 64, 64, IColor::MakeRGB24( 255, 255, 255 ) ) ), PixelFormat::YUV24 ) );
    encoder.WriteBitmap( Converter::Convert( std::shared_ptr<Bitmap<PixelFormat::RGB24>>( new Bitmap<PixelFormat::RGB24>( 65, 65, IColor::MakeRGB24( 255, 255, 255 ) ) ), PixelFormat::YUV24 ) );
};

ASSERT_THROWS( f, std::runtime_error );
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END
