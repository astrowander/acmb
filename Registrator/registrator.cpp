#include "registrator.h"
#include "./../Transforms/converter.h"
#include "./../Transforms/debayertransform.h"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

ACMB_NAMESPACE_BEGIN

void SortStars(std::vector<Star>& stars)
{
    if (!stars.empty())
    {
        std::sort(stars.begin(), stars.end(), [](auto& a, auto& b) {return a.luminance > b.luminance; });
        auto maxLuminance = stars[0].luminance;

        for (auto& star : stars)
        {
            star.luminance /= maxLuminance;
        }
    }
}

Registrator::Registrator( double threshold, uint32_t _minStarSize, uint32_t _maxStarSize )
:_threshold( threshold )
, _minStarSize( _minStarSize )
, _maxStarSize( _maxStarSize )
{

}

void Registrator::Registrate(std::shared_ptr<IBitmap> pBitmap)
{
    if ( !pBitmap )
        throw std::invalid_argument( "pBitmap is null" );
    const Rect area{0, 0, int(pBitmap->GetWidth()), int(pBitmap->GetHeight())};
    Registrate(std::move(pBitmap), area);
}

void Registrator::Registrate(std::shared_ptr<IBitmap> pBitmap, Rect area)
{
    if (!pBitmap)
        throw std::invalid_argument("pBitmap is null");
    if (!area.IsValid() || area.x < 0 || area.y < 0 ||
        area.x > int(pBitmap->GetWidth()) - area.width || area.y > int(pBitmap->GetHeight()) - area.height)
        throw std::invalid_argument("Star detection area must be inside the image");

    const auto [hTileCount, vTileCount] = GetTileCounts(area.width, area.height);
    
    _stars.clear();
    _stars.resize(hTileCount * vTileCount);

    if (GetColorSpace(pBitmap->GetPixelFormat()) == ColorSpace::Gray)
    {
        _pBitmap = pBitmap->Clone();
    }
    else if (GetColorSpace(pBitmap->GetPixelFormat()) == ColorSpace::Bayer)
    {
        auto pDebayer = DebayerTransform::Create(pBitmap, pBitmap->GetCameraSettings());
        _pBitmap = pDebayer->RunAndGetBitmap();
        auto pConverter = Converter::Create( _pBitmap, PixelFormat::Gray16 );
        _pBitmap = pConverter->RunAndGetBitmap();
    }   
    else
    {
        auto pConverter = Converter::Create(pBitmap, BytesPerChannel(pBitmap->GetPixelFormat()) == 1 ? PixelFormat::Gray8 : PixelFormat::Gray16);
        _pBitmap = pConverter->RunAndGetBitmap();
    }

    _pBitmapCopy = _pBitmap->Clone();

    oneapi::tbb::parallel_for( oneapi::tbb::blocked_range<int>( 0, hTileCount * vTileCount ), [this, area, hTileCount] ( const oneapi::tbb::blocked_range<int>& range )
    {
        for ( int i = range.begin(); i < range.end(); ++i )
        {
            const int x = int(i % hTileCount) * int(tileSize);
            const int y = int(i / hTileCount) * int(tileSize);
            const Rect roi{area.x + x, area.y + y,
                std::min(int(tileSize), area.width - x), std::min(int(tileSize), area.height - y)};

            std::vector<Star> tileStars;
            if ( BytesPerChannel( _pBitmap->GetPixelFormat() ) == 1 )
            {
                tileStars = Registrate<PixelFormat::Gray8>(roi, area);
            }
            else
            {
                tileStars = Registrate<PixelFormat::Gray16>(roi, area);
            }

            SortStars( tileStars );

            _stars[i] = tileStars;
        }
    } );
}

const std::vector<std::vector<Star>>& Registrator::GetStars() const
{
    return _stars;
}

ACMB_NAMESPACE_END
