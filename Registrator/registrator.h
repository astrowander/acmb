#pragma once
#include "../Transforms/converter.h"
#include "../Codecs/imagedecoder.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include "star.h"

ACMB_NAMESPACE_BEGIN
/// <summary>
/// Find stars on image and returns them in a list
/// </summary>
class Registrator
{
public:
    /// Nominal size of a tile used to estimate the detection threshold.
    static constexpr uint32_t tileSize = 600;

private:
    std::shared_ptr<IBitmap> _pBitmap;
    std::shared_ptr<IBitmap> _pBitmapCopy;
    double _threshold = 40;
    int _minStarSize = 5;
    int _maxStarSize = 25;

    std::vector<std::vector<Star>> _stars;

public:
    Registrator() = default;
    /// Creates registarator with given threshold (star will be detected if its luminosity more than threshold percent above median level)
    /// Also star will be placed to list only if its size more than minStarSize and less than maxStarSize
    Registrator( double threshold, uint32_t _minStarSize = 5, uint32_t _maxStarSize = 25);
    /// Detects stars in the given image
    void Registrate(std::shared_ptr<IBitmap> pBitmap);
    /// Detects stars inside a rectangle and returns positions in image coordinates.
    void Registrate(std::shared_ptr<IBitmap> pBitmap, Rect area);
    /// Returns list of detected stars
    const std::vector<std::vector<Star>>& GetStars() const;   
    
private:

    template <PixelFormat pixelFormat>
    void DetectStars(Rect area, int columns, int rows);

    template<typename ChannelType>
    static void MeasureStarMoments(Star& star, const ChannelType* data, size_t width, Rect area, double background)
    {
        const int left = std::max(area.x, star.rect.x - star.rect.width);
        const int top = std::max(area.y, star.rect.y - star.rect.height);
        const int right = std::min(area.GetRight(), star.rect.x + 2 * star.rect.width);
        const int bottom = std::min(area.GetBottom(), star.rect.y + 2 * star.rect.height);
        double flux = 0.0, absoluteFlux = 0.0;
        PointD weightedPosition{};
        star.m = {};
        // Signed residuals allow positive and negative background noise to cancel.
        // Use the same aperture and weights for flux, centroid and covariance.
        for (int y = top; y < bottom; ++y)
            for (int x = left; x < right; ++x)
            {
                const double weight = double(data[y * width + x]) - background;
                flux += weight;
                absoluteFlux += std::abs(weight);
                weightedPosition.x += (x - left) * weight;
                weightedPosition.y += (y - top) * weight;
            }
        // Avoid dividing by nonpositive or nearly cancelled flux.
        if (!std::isfinite(flux) || flux <= 0.0 || flux <= 1e-6 * absoluteFlux)
            return;
        const PointD center{left + weightedPosition.x / flux, top + weightedPosition.y / flux};
        if (!std::isfinite(center.x) || !std::isfinite(center.y)
            || center.x < left || center.x >= right || center.y < top || center.y >= bottom)
            return;
        Star::MomentMatrix moments;
        for (int y = top; y < bottom; ++y)
            for (int x = left; x < right; ++x)
            {
                const double weight = double(data[y * width + x]) - background;
                const double dx = x - center.x, dy = y - center.y;
                moments.xx += dx * dx * weight;
                moments.yy += dy * dy * weight;
                moments.xy += dx * dy * weight;
            }
        moments.xx /= flux;
        moments.yy /= flux;
        moments.xy /= flux;
        if (!std::isfinite(moments.xx) || !std::isfinite(moments.yy) || !std::isfinite(moments.xy)
            || moments.xx <= 0.0 || moments.yy <= 0.0)
            return;
        const double scale = std::max(moments.xx, moments.yy);
        const double xx = moments.xx / scale, yy = moments.yy / scale, xy = moments.xy / scale;
        if (!std::isfinite(xy) || std::fma(xx, yy, -xy * xy) <= 0.0)
            return;
        star.center = center;
        star.m = moments;
    }

};

ACMB_NAMESPACE_END
