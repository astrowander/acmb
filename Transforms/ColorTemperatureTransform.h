#pragma once
#include "basetransform.h"

#include <array>

ACMB_NAMESPACE_BEGIN

class ColorTemperatureTransform final : public BaseTransform
{
public:
    /// Target temperature in kelvin, from 1000 to 40000. Below 6500 K
    /// warms the image, above 6500 K cools it, and 6500 K is neutral.
    using Settings = float;

    static constexpr int minTemperature = 1000;
    static constexpr int neutralTemperature = 6500;
    static constexpr int maxTemperature = 40000;

    static std::shared_ptr<ColorTemperatureTransform> Create( IBitmapPtr pSrcBitmap, Settings temperature );
    static std::shared_ptr<ColorTemperatureTransform> Create( PixelFormat pixelFormat, Settings temperature );
    static IBitmapPtr ApplyColorTemperature( IBitmapPtr pSrcBitmap, Settings temperature );
    static Settings Interpolate( const Settings& a, const Settings& b, double t );

    void Run() override;

private:
    ColorTemperatureTransform( PixelFormat pixelFormat, Settings temperature );
    void ValidateSettings() override;

    PixelFormat _pixelFormat;
    std::array<float, 3> _gains;
};

ACMB_NAMESPACE_END
