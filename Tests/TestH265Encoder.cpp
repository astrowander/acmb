#include "test.h"
#include "../Codecs/H265/H265Encoder.h"
#include "../Transforms/converter.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <array>
#include <cerrno>
#include <cstdlib>
#include <sstream>

ACMB_TESTS_NAMESPACE_BEGIN

BEGIN_SUITE( H265Encoder )

BEGIN_TEST( DecodesAllFramesInOrder )
    constexpr int width = 64;
    constexpr int height = 64;
    constexpr int tolerance = 8;
    constexpr std::array levels{ 32, 48, 80, 112, 144, 176, 208, 224, 192, 128, 64, 40 };

    H265Encoder encoder( H265Encoder::Preset::Medium );
    auto stream = std::make_shared<std::stringstream>();
    encoder.Attach( stream );
    encoder.SetFrameRate( 25 );

    std::vector<std::array<int, 3>> expected;
    for ( int level : levels )
    {
        auto bitmap = std::make_shared<Bitmap<PixelFormat::RGB24>>(
            width, height, IColor::MakeRGB24( level + 24, level, level - 24 ) );
        auto yuv = Converter::Convert( bitmap, PixelFormat::YUV24 );
        expected.push_back( { int( yuv->GetChannel( 0, 0, 0 ) ),
                              int( yuv->GetChannel( 0, 0, 1 ) ),
                              int( yuv->GetChannel( 0, 0, 2 ) ) } );
        encoder.WriteBitmap( yuv );
    }
    encoder.Detach();

    const auto encoded = stream->str();
    if ( encoded.empty() )
        throw std::runtime_error( "H.265 encoder produced no output" );
    std::vector<uint8_t> buffer( encoded.begin(), encoded.end() );
    buffer.resize( buffer.size() + AV_INPUT_BUFFER_PADDING_SIZE );

    const auto* codec = avcodec_find_decoder( AV_CODEC_ID_HEVC );
    std::unique_ptr<AVCodecParserContext, decltype( &av_parser_close )> parser(
        av_parser_init( AV_CODEC_ID_HEVC ), av_parser_close );
    auto freeContext = []( AVCodecContext* p ) { avcodec_free_context( &p ); };
    auto freeFrame = []( AVFrame* p ) { av_frame_free( &p ); };
    std::unique_ptr<AVCodecContext, decltype( freeContext )> context(
        avcodec_alloc_context3( codec ), freeContext );
    std::unique_ptr<AVFrame, decltype( freeFrame )> frame( av_frame_alloc(), freeFrame );
    if ( !codec || !parser || !context || !frame || avcodec_open2( context.get(), codec, nullptr ) < 0 )
        throw std::runtime_error( "Unable to open the FFmpeg HEVC decoder" );

    size_t frameIndex = 0;
    const auto decode = [&]( const AVPacket* packet )
    {
        if ( avcodec_send_packet( context.get(), packet ) < 0 )
            throw std::runtime_error( "FFmpeg rejected an H.265 packet" );

        int result;
        while ( ( result = avcodec_receive_frame( context.get(), frame.get() ) ) == 0 )
        {
            if ( frame->width != width || frame->height != height || frame->format != AV_PIX_FMT_YUV420P )
                throw std::runtime_error( "Unexpected H.265 frame dimensions or pixel format" );
            const auto& reference = expected.at( frameIndex++ );
            for ( int plane = 0; plane < 3; ++plane )
            {
                const int divisor = plane == 0 ? 1 : 2;
                const int x = width / divisor / 2;
                const int y = height / divisor / 2;
                const int sample = frame->data[plane][y * frame->linesize[plane] + x];
                if ( std::abs( sample - reference[plane] ) > tolerance )
                    throw std::runtime_error( "Unexpected sample in H.265 frame " + std::to_string( frameIndex - 1 )
                                              + ", plane " + std::to_string( plane ) );
            }
        }
        if ( result != ( packet ? AVERROR( EAGAIN ) : AVERROR_EOF ) )
            throw std::runtime_error( "FFmpeg failed to decode the H.265 stream" );
    };

    AVPacket packet{};
    size_t offset = 0;
    while ( offset < encoded.size() )
    {
        const int consumed = av_parser_parse2( parser.get(), context.get(), &packet.data, &packet.size,
                                               buffer.data() + offset, int( encoded.size() - offset ),
                                               AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0 );
        if ( consumed < 0 || ( consumed == 0 && packet.size == 0 ) )
            throw std::runtime_error( "FFmpeg could not parse the H.265 stream" );
        offset += consumed;
        if ( packet.size > 0 )
            decode( &packet );
    }
    if ( av_parser_parse2( parser.get(), context.get(), &packet.data, &packet.size, nullptr, 0,
                           AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0 ) < 0 )
        throw std::runtime_error( "FFmpeg could not flush the H.265 parser" );
    if ( packet.size > 0 )
        decode( &packet );
    decode( nullptr );
    EXPECT_EQ( expected.size(), frameIndex );
END_TEST

BEGIN_TEST( TestUnsupportedPixelFormat )
auto f = []
{
    H265Encoder encoder( H265Encoder::Preset::Medium );
    std::shared_ptr<std::stringstream> pStream( new std::stringstream );
    encoder.Attach( pStream );
    const auto fillColor = std::make_shared<Color<PixelFormat::Gray8>>( 255 );
    encoder.WriteBitmap( std::shared_ptr<Bitmap<PixelFormat::Gray8>>( new Bitmap<PixelFormat::Gray8>( 64, 64, fillColor ) ) );
};

ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestNullBitmap )
auto f = []
{
    H265Encoder encoder( H265Encoder::Preset::Medium );
    std::shared_ptr<std::stringstream> pStream( new std::stringstream );
    encoder.Attach( pStream );
    encoder.WriteBitmap( nullptr );
};

ASSERT_THROWS( f, std::invalid_argument );
END_TEST

BEGIN_TEST( TestSizeMismatch )
auto f = []
{
    H265Encoder encoder( H265Encoder::Preset::Medium );
    std::shared_ptr<std::stringstream> pStream( new std::stringstream );
    encoder.Attach( pStream );
    const auto fillColor = std::make_shared<Color<PixelFormat::RGB24>>( 255, 255, 255 );
    encoder.WriteBitmap( Converter::Convert( std::shared_ptr<Bitmap<PixelFormat::RGB24>>( new Bitmap<PixelFormat::RGB24>( 64, 64, fillColor ) ), PixelFormat::YUV24 ) );
    encoder.WriteBitmap( Converter::Convert( std::shared_ptr<Bitmap<PixelFormat::RGB24>>( new Bitmap<PixelFormat::RGB24>( 65, 65, fillColor ) ), PixelFormat::YUV24 ) );
};

ASSERT_THROWS( f, std::runtime_error );
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END
