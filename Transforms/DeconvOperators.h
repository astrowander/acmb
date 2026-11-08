#pragma once
#include <algorithm>
#include <array>
#include <vector>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace acmb::detail
{
// Cache supplies GetPSF(pixel) and GetMaxRadius(). It stays immutable while
// operators run. Each forward tile owns its output pixels; no atomics or shared
// accumulation buffers are needed, regardless of spatial PSF variation.
template<size_t Channels, class Cache>
void ApplyPSFForward(const std::vector<double>& input, std::vector<double>& output,
    int width, int height, const Cache& cache)
{
    output.assign(size_t(width) * height * Channels, 0.0);
    constexpr int tileWidth = 128, tileHeight = 32;
    const int columns = (width + tileWidth - 1) / tileWidth;
    const int rows = (height + tileHeight - 1) / tileHeight;
    const int maxRadius = cache.GetMaxRadius();
    tbb::parallel_for(tbb::blocked_range<int>(0, columns * rows, 1), [&](const auto& range)
    {
        for (int tile = range.begin(); tile != range.end(); ++tile)
        {
            const int left = (tile % columns) * tileWidth;
            const int top = (tile / columns) * tileHeight;
            const int right = std::min(width, left + tileWidth);
            const int bottom = std::min(height, top + tileHeight);
            const int sourceLeft = std::max(0, left - maxRadius);
            const int sourceRight = std::min(width, right + maxRadius);
            const int sourceTop = std::max(0, top - maxRadius);
            const int sourceBottom = std::min(height, bottom + maxRadius);
            // Preserve raster source order for every destination: parallel and
            // serial execution sum the same contributions in the same order.
            for (int y = sourceTop; y < sourceBottom; ++y)
                for (int x = sourceLeft; x < sourceRight; ++x)
                {
                    const auto& psf = cache.GetPSF(y * width + x);
                    const int radius = psf.size / 2;
                    const int pxBegin = std::max(0, left - x + radius);
                    const int pxEnd = std::min(psf.size, right - x + radius);
                    const int pyBegin = std::max(0, top - y + radius);
                    const int pyEnd = std::min(psf.size, bottom - y + radius);
                    if (pxBegin >= pxEnd || pyBegin >= pyEnd) continue;
                    const double* source = input.data() + (size_t(y) * width + x) * Channels;
                    for (int py = pyBegin; py < pyEnd; ++py)
                    {
                        const double* weights = psf.data.data() + size_t(py) * psf.size;
                        double* destination = output.data()
                            + (size_t(y + py - radius) * width + x + pxBegin - radius) * Channels;
                        for (int px = pxBegin; px < pxEnd; ++px, destination += Channels)
                            for (size_t c = 0; c < Channels; ++c)
                                destination[c] += source[c] * weights[px];
                    }
                }
        }
    });
}

template<size_t Channels, class Cache>
void ApplyPSFTranspose(const std::vector<double>& input, std::vector<double>& output,
    int width, int height, const Cache& cache)
{
    output.resize(size_t(width) * height * Channels);
    tbb::parallel_for(tbb::blocked_range<int>(0, height, 4), [&](const auto& range)
    {
        for (int y = range.begin(); y != range.end(); ++y)
            for (int x = 0; x < width; ++x)
            {
                const auto& psf = cache.GetPSF(y * width + x);
                const int radius = psf.size / 2;
                const int pxBegin = std::max(0, radius - x);
                const int pxEnd = std::min(psf.size, width - x + radius);
                const int pyBegin = std::max(0, radius - y);
                const int pyEnd = std::min(psf.size, height - y + radius);
                std::array<double, Channels> sum{};
                for (int py = pyBegin; py < pyEnd; ++py)
                {
                    const double* weights = psf.data.data() + size_t(py) * psf.size;
                    const double* source = input.data()
                        + (size_t(y + py - radius) * width + x + pxBegin - radius) * Channels;
                    for (int px = pxBegin; px < pxEnd; ++px, source += Channels)
                        for (size_t c = 0; c < Channels; ++c)
                            sum[c] += source[c] * weights[px];
                }
                double* destination = output.data() + (size_t(y) * width + x) * Channels;
                for (size_t c = 0; c < Channels; ++c)
                    destination[c] = sum[c];
            }
    });
}
// Half-sample reflection preserves both constant images and total flux, including
// kernels wider than the image. The two separable passes use double precision.
template<size_t Channels>
void ReconvolveCircular(const std::vector<double>& input, std::vector<double>& output,
    int width, int height, const std::vector<double>& weights, std::vector<double>& horizontal)
{
    horizontal.resize(input.size());
    output.resize(input.size());
    const int radius = int(weights.size() / 2);
    const auto reflect = [](int coordinate, int extent)
    {
        const int period = 2 * extent;
        coordinate %= period;
        if (coordinate < 0) coordinate += period;
        return coordinate < extent ? coordinate : period - 1 - coordinate;
    };
    for (int pass = 0; pass < 2; ++pass)
    {
        const auto& source = pass == 0 ? input : horizontal;
        auto& destination = pass == 0 ? horizontal : output;
        tbb::parallel_for(0, height, [&](int y)
        {
            for (int x = 0; x < width; ++x)
                for (size_t c = 0; c < Channels; ++c)
                {
                    double sum = 0;
                    for (int k = 0; k < int(weights.size()); ++k)
                    {
                        const int sx = pass == 0 ? reflect(x + k - radius, width) : x;
                        const int sy = pass == 0 ? y : reflect(y + k - radius, height);
                        sum += source[(size_t(sy) * width + sx) * Channels + c] * weights[k];
                    }
                    destination[(size_t(y) * width + x) * Channels + c] = sum;
                }
        });
    }
}

template<size_t Channels>
void ReconvolveCircular(const std::vector<double>& input, std::vector<double>& output,
    int width, int height, const std::vector<double>& weights)
{
    std::vector<double> scratch;
    ReconvolveCircular<Channels>(input, output, width, height, weights, scratch);
}

}
