#include "BitmapDivisor.h"
#include "HistogramBuilder.h"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <array>
#include <map>
#include <mutex>

ACMB_NAMESPACE_BEGIN

template <PixelFormat pixelFormat>
class BitmapDivisor_ final : public BitmapDivisor
{
    using ChannelType = typename PixelFormatTraits<pixelFormat>::ChannelType;    

    using Percentiles = std::array<float, PixelFormatTraits<pixelFormat>::channelCount>;
    inline static std::mutex _percentileMutex;
    inline static std::map<std::weak_ptr<IBitmap>, Percentiles, std::owner_less<>> _cachedPercentiles;

    static Percentiles GetFlatPercentiles(const IBitmapPtr& flat)
    {
        {
            std::lock_guard lock(_percentileMutex);
            if (const auto found = _cachedPercentiles.find(flat); found != _cachedPercentiles.end())
                return found->second;
            std::erase_if(_cachedPercentiles, [](const auto& entry) { return entry.first.expired(); });
        }
        auto histogram = HistogramBuilder::Create(flat);
        histogram->BuildHistogram();
        Percentiles percentiles{};
        for (uint32_t ch = 0; ch < percentiles.size(); ++ch)
            percentiles[ch] = histogram->GetChannelStatistics(ch).topPercentile;
        std::lock_guard lock(_percentileMutex);
        _cachedPercentiles.emplace(flat, percentiles);
        return percentiles;
    }

public:

    BitmapDivisor_( IBitmapPtr pSrcBitmap, const Settings& settings )
    : BitmapDivisor( pSrcBitmap, settings )
    {
    }

    virtual void Run() override
    {
        auto pSrcBitmap = std::static_pointer_cast< Bitmap<pixelFormat> >( _pSrcBitmap );
        auto pDivisor = std::static_pointer_cast< Bitmap<pixelFormat> >( _settings.pDivisor );
        constexpr uint32_t channelCount = PixelFormatTraits<pixelFormat>::channelCount;
        using ChannelType = typename PixelFormatTraits<pixelFormat>::ChannelType;

        const float srcBlackLevel = pSrcBitmap->GetCameraSettings() ? pSrcBitmap->GetCameraSettings()->blackLevel : 0;
        const float divisorBlackLevel = pDivisor->GetCameraSettings() ? pDivisor->GetCameraSettings()->blackLevel : 0;
        
        constexpr ColorSpace colorSpace = GetColorSpace( pixelFormat );
        const auto percentiles = GetFlatPercentiles(pDivisor);
        if constexpr ( colorSpace == ColorSpace::Gray || colorSpace == ColorSpace::Bayer )
        {            
            const auto camera = pDivisor->GetCameraSettings();
            const std::array<int, 4> channels{0, 1, 1, 2};
            std::array<float, 4> pivots{};
            for (size_t pos = 0; pos < pivots.size(); ++pos)
                pivots[pos] = divisorBlackLevel + (percentiles[0] - divisorBlackLevel) /
                    (camera ? camera->channelPremultipiers[channels[pos]] : 1.0f);

            const float maxChannel = pSrcBitmap->GetCameraSettings() ? float( pSrcBitmap->GetCameraSettings()->maxChannel ) : float( PixelFormatTraits<pixelFormat>::channelMax );

            oneapi::tbb::parallel_for( oneapi::tbb::blocked_range<int>( 0, _pSrcBitmap->GetHeight() ), [&] ( const oneapi::tbb::blocked_range<int>& range )
            {
                for ( int y = range.begin(); y < range.end(); ++y )
                {
                    auto pSrcScanline = pSrcBitmap->GetScanline( y );
                    auto pDivisorScanline = pDivisor->GetScanline( y );

                    for ( uint32_t x = 0; x < pSrcBitmap->GetWidth(); ++x )
                    {
                        const auto subpixelIndex = (x % 2) + (2 * (y % 2));
                        const size_t index = x * channelCount;
                        const float srcValue = pSrcScanline[index];
                        const float divisorValue = pDivisorScanline[index];
                        float coeff = std::max( 1.0f, (pivots[subpixelIndex] - divisorBlackLevel) / (divisorValue - divisorBlackLevel) );
                        coeff = 1.0f + (coeff - 1.0f) * (_settings.intensity / 100.0f);
                        const float res = std::min( srcBlackLevel + std::max( 0.0f, srcValue - srcBlackLevel ) * coeff, maxChannel );
                        pSrcScanline[index] = ChannelType( res );
                    }
                }
            } );
        }
        else if ( colorSpace == ColorSpace::RGB )
        {
            const auto camera = pSrcBitmap->GetCameraSettings();
            Percentiles pivots{};
            for (size_t ch = 0; ch < pivots.size(); ++ch)
                pivots[ch] = srcBlackLevel + (percentiles[ch] - srcBlackLevel) /
                    (camera ? camera->channelPremultipiers[ch] : 1.0f);

            const float maxChannel = pSrcBitmap->GetCameraSettings() ? float( pSrcBitmap->GetCameraSettings()->maxChannel ) : float( PixelFormatTraits<pixelFormat>::channelMax );
            oneapi::tbb::parallel_for( oneapi::tbb::blocked_range<int>( 0, _pSrcBitmap->GetHeight() ), [&] ( const oneapi::tbb::blocked_range<int>& range )
            {
                for ( int y = range.begin(); y < range.end(); ++y )
                {
                    auto pSrcPixel = pSrcBitmap->GetScanline( y );
                    auto pDivisorPixel = pDivisor->GetScanline( y );

                    for ( uint32_t x = 0; x < pSrcBitmap->GetWidth(); ++x )
                    {
                        for ( uint32_t ch = 0; ch < channelCount; ++ch )
                        {
                            float coeff = std::max( 1.0f, (pivots[ch] - srcBlackLevel) / (*pDivisorPixel - srcBlackLevel) );
                            coeff = 1.0f + (coeff - 1.0f) * (_settings.intensity / 100.0f);
                            *pSrcPixel = ChannelType( std::min( srcBlackLevel + std::max( 0.0f, *pSrcPixel - srcBlackLevel ) * coeff, maxChannel ) );

                            ++pDivisorPixel;
                            ++pSrcPixel;
                        }
                    }
                }
            } );
        }

        this->_pDstBitmap = this->_pSrcBitmap;
    }

    virtual void ValidateSettings() override
    {
        if ( !ArePixelFormatsCompatible( _pSrcBitmap->GetPixelFormat(), _settings.pDivisor->GetPixelFormat() ) )
            throw std::invalid_argument( "bitmaps should have the same pixel format" );

        if ( _pSrcBitmap->GetWidth() != _settings.pDivisor->GetWidth() || _pSrcBitmap->GetHeight() != _settings.pDivisor->GetHeight() )
            throw std::invalid_argument( "bitmaps should have the same size" );
    }
};

BitmapDivisor::BitmapDivisor( IBitmapPtr pSrcBitmap, const Settings& settings )
    : BaseTransform( pSrcBitmap )
    , _settings( settings )
{
}

std::shared_ptr<BitmapDivisor> BitmapDivisor::Create( IBitmapPtr pSrcBitmap, const Settings& settings )
{
    if ( !pSrcBitmap )
        throw std::invalid_argument( "pSrcBitmap is null" );

    if ( !settings.pDivisor )
        throw std::invalid_argument( "pDivisor is null" );

    if ( !ArePixelFormatsCompatible( pSrcBitmap->GetPixelFormat(), settings.pDivisor->GetPixelFormat() ) )
        throw std::invalid_argument( "bitmaps should have the same pixel format" );

    if ( pSrcBitmap->GetWidth() != settings.pDivisor->GetWidth() || pSrcBitmap->GetHeight() != settings.pDivisor->GetHeight() )
        throw std::invalid_argument( "bitmaps should have the same size" );

    switch ( pSrcBitmap->GetPixelFormat() )
    {
        case PixelFormat::Gray8:
            return std::make_shared<BitmapDivisor_<PixelFormat::Gray8>>( pSrcBitmap, settings );
        case PixelFormat::Gray16:
            return std::make_shared<BitmapDivisor_<PixelFormat::Gray16>>( pSrcBitmap, settings );
        case PixelFormat::Bayer16:
            return std::make_shared<BitmapDivisor_<PixelFormat::Bayer16>>( pSrcBitmap, settings );
        case PixelFormat::RGB24:
            return std::make_shared<BitmapDivisor_<PixelFormat::RGB24>>( pSrcBitmap, settings );
        case PixelFormat::RGB48:
            return std::make_shared<BitmapDivisor_<PixelFormat::RGB48>>( pSrcBitmap, settings );
        default:
            throw std::runtime_error( "unsupported pixel format" );
    }
}

std::shared_ptr<BitmapDivisor> BitmapDivisor::Create( PixelFormat srcPixelFormat, const Settings& settings )
{
    if ( !settings.pDivisor )
        throw std::invalid_argument( "pDivisor is null" );

    switch ( srcPixelFormat )
    {
        case PixelFormat::Gray8:
            return std::make_shared<BitmapDivisor_<PixelFormat::Gray8>>( nullptr, settings );
        case PixelFormat::Gray16:
            return std::make_shared<BitmapDivisor_<PixelFormat::Gray16>>( nullptr, settings );
        case PixelFormat::Bayer16:
            return std::make_shared<BitmapDivisor_<PixelFormat::Gray16>>( nullptr, settings );
        case PixelFormat::RGB24:
            return std::make_shared<BitmapDivisor_<PixelFormat::RGB24>>( nullptr, settings );
        case PixelFormat::RGB48:
            return std::make_shared<BitmapDivisor_<PixelFormat::RGB48>>( nullptr, settings );
        default:
            throw std::runtime_error( "unsupported pixel format" );
    }
}

IBitmapPtr BitmapDivisor::Divide( IBitmapPtr pSrcBitmap, const Settings& settings )
{
    auto pSubtractor = Create( pSrcBitmap, settings );
    return pSubtractor->RunAndGetBitmap();
}

ACMB_NAMESPACE_END
