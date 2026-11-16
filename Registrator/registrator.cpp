#include "registrator.h"
#include "./../Transforms/converter.h"
#include "./../Transforms/debayertransform.h"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

ACMB_NAMESPACE_BEGIN

namespace
{
template<typename ChannelType>
bool HasSignificantPeak(const Star& star, const ChannelType* pixels, size_t stride, Rect area,
    std::vector<double>& background)
{
    // Sample just outside the footprint so the noise estimate includes local
    // structure, such as a bright star's halo.
    const auto& bounds = star.rect;
    const int margin = std::max(2, std::max(bounds.width, bounds.height) / 4);
    background.clear();
    for (int y = std::max(area.y, bounds.y - margin); y < std::min(area.GetBottom(), bounds.GetBottom() + margin); ++y)
        for (int x = std::max(area.x, bounds.x - margin); x < std::min(area.GetRight(), bounds.GetRight() + margin); ++x)
            if (x < bounds.x || x >= bounds.GetRight() || y < bounds.y || y >= bounds.GetBottom())
                background.push_back(pixels[size_t(y) * stride + x]);
    if (background.empty())
        return false;

    const auto median = background.begin() + background.size() / 2;
    std::nth_element(background.begin(), median, background.end());
    const double level = *median;
    for (auto& value : background)
        value = std::abs(value - level);
    std::nth_element(background.begin(), median, background.end());
    const double noise = std::max(0.5, 1.4826 * *median);

    // A small binomial kernel measures the peak without relying on one pixel.
    const int centerX = int(std::lround(star.center.x));
    const int centerY = int(std::lround(star.center.y));
    const auto smoothed = [&](int x, int y)
    {
        double sum = 0;
        int weightSum = 0;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int px = x + dx, py = y + dy;
                if (px < area.x || px >= area.GetRight() || py < area.y || py >= area.GetBottom())
                    continue;
                const int weight = (2 - std::abs(dx)) * (2 - std::abs(dy));
                sum += weight * double(pixels[size_t(py) * stride + px]);
                weightSum += weight;
            }
        return sum / weightSum;
    };

    double peak = -1;
    Point peakPosition{};
    for (int y = std::max(bounds.y, centerY - 1); y <= std::min(bounds.GetBottom() - 1, centerY + 1); ++y)
        for (int x = std::max(bounds.x, centerX - 1); x <= std::min(bounds.GetRight() - 1, centerX + 1); ++x)
        {
            const double value = smoothed(x, y);
            if (value > peak)
            {
                peak = value;
                peakPosition = {x, y};
            }
        }

    constexpr double minPeakSignalToNoise = 3.5;
    if (peak - level < minPeakSignalToNoise * noise)
        return false;

    for (int y = std::max(area.y, peakPosition.y - 1); y <= std::min(area.GetBottom() - 1, peakPosition.y + 1); ++y)
        for (int x = std::max(area.x, peakPosition.x - 1); x <= std::min(area.GetRight() - 1, peakPosition.x + 1); ++x)
            if (smoothed(x, y) > peak)
                return false;
    return true;
}

bool HasStarShape(const Star& star, const Star::MomentMatrix& sums, int seedX, int seedY)
{
    if (star.pixelCount < 3)
        return false;

    const double x = star.center.x - seedX, y = star.center.y - seedY;
    // Include the variance of a unit pixel to make the estimate meaningful
    // for undersampled sources.
    constexpr double pixelVariance = 1.0 / 12;
    const double xx = sums.xx / star.luminance - x * x + pixelVariance;
    const double yy = sums.yy / star.luminance - y * y + pixelVariance;
    const double xy = sums.xy / star.luminance - x * y;
    const double trace = xx + yy;
    const double difference = std::hypot(xx - yy, 2 * xy);
    constexpr double maxAxisRatio = 4;
    return trace + difference <= maxAxisRatio * maxAxisRatio * (trace - difference);
}
}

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

    if (BytesPerChannel(_pBitmap->GetPixelFormat()) == 1)
        DetectStars<PixelFormat::Gray8>(area, hTileCount, vTileCount);
    else
        DetectStars<PixelFormat::Gray16>(area, hTileCount, vTileCount);
}

template<PixelFormat pixelFormat>
void Registrator::DetectStars(Rect area, int columns, int rows)
{
    using ChannelType = typename PixelFormatTraits<pixelFormat>::ChannelType;
    constexpr int tileWidth = int(tileSize);
    constexpr auto maxChannel = std::numeric_limits<ChannelType>::max();
    constexpr auto clippedLevel = ChannelType(maxChannel * 0.9 + 0.5);
    auto bitmap = std::static_pointer_cast<Bitmap<pixelFormat>>(_pBitmap);
    const auto original = std::static_pointer_cast<const Bitmap<pixelFormat>>(_pBitmapCopy);
    const auto* pixels = original->GetData().data();
    const size_t stride = bitmap->GetWidth();
    auto* residuals = bitmap->GetScanline(0);
    std::vector<ChannelType> medians(_stars.size());

    // Compute local thresholds independently, then use one shared foreground map
    // so a connected region can span multiple tiles.
    oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, columns * rows), [&](const auto& range)
    {
        std::vector<ChannelType> samples;
        for (int i = range.begin(); i < range.end(); ++i)
        {
            const int column = i % columns;
            const int row = i / columns;
            const int left = area.x + column * tileWidth;
            const int top = area.y + row * tileWidth;
            const int right = column + 1 == columns ? area.GetRight() : left + tileWidth;
            const int bottom = row + 1 == rows ? area.GetBottom() : top + tileWidth;
            const int width = right - left;
            samples.resize(size_t(width) * (bottom - top));
            for (int y = top; y < bottom; ++y)
                std::copy_n(pixels + size_t(y) * stride + left, width, samples.data() + size_t(y - top) * width);

            auto median = samples.begin() + samples.size() / 2;
            std::nth_element(samples.begin(), median, samples.end());
            medians[i] = *median;
            const auto threshold = ChannelType(std::clamp(*median * (1 + _threshold / 100), 0.0, double(maxChannel)));

            for (int y = top; y < bottom; ++y)
            {
                auto* line = residuals + size_t(y) * stride;
                for (int x = left; x < right; ++x)
                    line[x] = line[x] > threshold ? line[x] - threshold : 0;
            }
        }
    });

    std::vector<Point> pending;
    std::vector<double> background;
    for (int y = area.y; y < area.GetBottom(); ++y)
        for (int x = area.x; x < area.GetRight(); ++x)
        {
            if (!residuals[size_t(y) * stride + x])
                continue;

            Star star{};
            Star::MomentMatrix shape{};
            int left = x, right = x, top = y, bottom = y;
            const auto visit = [&](int px, int py)
            {
                const size_t index = size_t(py) * stride + px;
                const double flux = residuals[index];
                if (flux == 0)
                    return;

                residuals[index] = 0;
                pending.push_back({px, py});
                ++star.pixelCount;
                star.isClipped = star.isClipped || pixels[index] >= clippedLevel;
                star.luminance += flux;
                star.center.x += px * flux;
                star.center.y += py * flux;
                const double dx = px - x, dy = py - y;
                shape.xx += dx * dx * flux;
                shape.yy += dy * dy * flux;
                shape.xy += dx * dy * flux;
                left = std::min(left, px);
                right = std::max(right, px);
                top = std::min(top, py);
                bottom = std::max(bottom, py);
            };

            visit(x, y);
            while (!pending.empty())
            {
                const auto point = pending.back();
                pending.pop_back();
                const int lastX = std::min(area.GetRight() - 1, point.x + 1);
                const int lastY = std::min(area.GetBottom() - 1, point.y + 1);
                for (int ny = std::max(area.y, point.y - 1); ny <= lastY; ++ny)
                    for (int nx = std::max(area.x, point.x - 1); nx <= lastX; ++nx)
                        visit(nx, ny);
            }

            star.rect = {left, top, right - left + 1, bottom - top + 1};
            if (star.rect.width < _minStarSize || star.rect.width > _maxStarSize ||
                star.rect.height < _minStarSize || star.rect.height > _maxStarSize)
                continue;

            const int column = std::min((x - area.x) / tileWidth, columns - 1);
            const int row = std::min((y - area.y) / tileWidth, rows - 1);
            const int tile = row * columns + column;
            star.center.x /= star.luminance;
            star.center.y /= star.luminance;
            if (!HasStarShape(star, shape, x, y) || !HasSignificantPeak(star, pixels, stride, area, background))
                continue;
            // Keep the detection centroid if the signed moment estimate is unreliable.
            MeasureStarMoments(star, pixels, stride, area, medians[tile]);
            _stars[tile].push_back(star);
        }

    for (auto& stars : _stars)
        SortStars(stars);
}

const std::vector<std::vector<Star>>& Registrator::GetStars() const
{
    return _stars;
}

ACMB_NAMESPACE_END
