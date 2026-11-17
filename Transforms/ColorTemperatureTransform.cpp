#include "ColorTemperatureTransform.h"
#include "ChannelEqualizer.h"

#include <algorithm>
#include <cmath>

ACMB_NAMESPACE_BEGIN

namespace
{
    std::array<float, 3> TemperatureToRgb( float temperature )
    {
        // Tanner Helland's fit to black-body RGB data.
        // https://tannerhelland.com/2012/09/18/convert-temperature-rgb-algorithm-code.html
        const float t = temperature / 100.0f;
        const float red = t <= 66.0f ? 255.0f : 329.698727446f * std::pow( t - 60.0f, -0.1332047592f );
        const float green = t <= 66.0f ? 99.4708025861f * std::log( t ) - 161.1195681661f
                                       : 288.1221695283f * std::pow( t - 60.0f, -0.0755148492f );
        float blue = 0.0f;
        if ( t >= 66.0f )
            blue = 255.0f;
        else if ( t > 19.0f )
            blue = 138.5177312231f * std::log( t - 10.0f ) - 305.0447927307f;

        return { std::clamp( red, 0.0f, 255.0f ), std::clamp( green, 0.0f, 255.0f ),
                 std::clamp( blue, 0.0f, 255.0f ) };
    }
}

ColorTemperatureTransform::ColorTemperatureTransform( PixelFormat pixelFormat, Settings temperature )
    : BaseTransform( nullptr )
    , _pixelFormat( pixelFormat )
{
    if ( pixelFormat != PixelFormat::RGB24 && pixelFormat != PixelFormat::RGB48 )
        throw std::invalid_argument( "ColorTemperatureTransform requires RGB24 or RGB48" );
    if ( !std::isfinite( temperature ) || temperature < minTemperature || temperature > maxTemperature )
        throw std::invalid_argument( "Color temperature must be between 1000 and 40000 K" );

    static const auto neutralRgb = TemperatureToRgb( neutralTemperature );
    const auto targetRgb = TemperatureToRgb( temperature );
    for ( size_t channel = 0; channel < _gains.size(); ++channel )
        _gains[channel] = targetRgb[channel] / neutralRgb[channel];
}

std::shared_ptr<ColorTemperatureTransform> ColorTemperatureTransform::Create( IBitmapPtr pSrcBitmap, Settings temperature )
{
    if ( !pSrcBitmap )
        throw std::invalid_argument( "pSrcBitmap is null" );

    auto pTransform = Create( pSrcBitmap->GetPixelFormat(), temperature );
    pTransform->SetSrcBitmap( pSrcBitmap );
    return pTransform;
}

std::shared_ptr<ColorTemperatureTransform> ColorTemperatureTransform::Create( PixelFormat pixelFormat, Settings temperature )
{
    return std::shared_ptr<ColorTemperatureTransform>( new ColorTemperatureTransform( pixelFormat, temperature ) );
}

IBitmapPtr ColorTemperatureTransform::ApplyColorTemperature( IBitmapPtr pSrcBitmap, Settings temperature )
{
    return Create( pSrcBitmap, temperature )->RunAndGetBitmap();
}

ColorTemperatureTransform::Settings ColorTemperatureTransform::Interpolate( const Settings& a, const Settings& b, double t )
{
    return static_cast<Settings>( std::lerp( static_cast<double>( a ), static_cast<double>( b ), t ) );
}

void ColorTemperatureTransform::ValidateSettings()
{
    if ( !_pSrcBitmap || _pSrcBitmap->GetPixelFormat() != _pixelFormat )
        throw std::invalid_argument( "ColorTemperatureTransform requires a source bitmap in the configured pixel format" );
}

void ColorTemperatureTransform::Run()
{
    ValidateSettings();
    if ( _gains == std::array{ 1.0f, 1.0f, 1.0f } )
    {
        _pDstBitmap = _pSrcBitmap;
        return;
    }

    _pDstBitmap = ChannelEqualizer::Equalize( _pSrcBitmap,
        {
            [gain = _gains[0]]( float value ) { return std::min( value * gain, 1.0f ); },
            [gain = _gains[1]]( float value ) { return std::min( value * gain, 1.0f ); },
            [gain = _gains[2]]( float value ) { return std::min( value * gain, 1.0f ); }
        } );
}

ACMB_NAMESPACE_END
