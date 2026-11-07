#pragma once
#include "SkyGroundSelection.h"
#include "PipelineFrame.h"
#include <functional>
#include <mutex>

namespace acmb::gui
{
inline RegionMask RasterizeSkyGroundMask(const SkyGroundSelection& selection, uint32_t width,
    uint32_t height, uint32_t sourceHeight, const std::function<bool()>& isCanceled = {})
{
    if (!selection.Valid() || !width || !height || !sourceHeight)
        throw std::invalid_argument("Invalid sky/ground mask parameters");
    auto mask = IBitmap::Create(width, height, PixelFormat::Gray16);
    std::vector<float> horizon(width);
    for (uint32_t x = 0; x < width; ++x)
        horizon[x] = selection.Height((x + 0.5f) / width);
    for (uint32_t y = 0; y < height; ++y) {
        if (isCanceled && isCanceled()) throw std::runtime_error("Preview canceled");
        auto row = reinterpret_cast<uint16_t*>(mask->GetPlanarScanline(y));
        for (uint32_t x = 0; x < width; ++x) {
            const float distance = (horizon[x] - (y + 0.5f) / height) * sourceHeight;
            float weight = distance >= 0 ? 1.0f : 0.0f;
            if (selection.featherWidth > 0) {
                const float t = std::clamp(0.5f + distance / selection.featherWidth, 0.0f, 1.0f);
                weight = t * t * (3.0f - 2.0f * t);
            }
            row[x] = static_cast<uint16_t>(std::lround(65535 * weight));
        }
    }
    return mask;
}

// Keep one preview and one export entry. UI-only changes do not rerasterize.
class SkyGroundMaskCache
{
    struct Entry {
        SkyGroundSelection selection;
        uint32_t width, height, sourceHeight;
        RegionMask mask;
    };
    std::mutex _mutex;
    std::vector<Entry> _entries;
public:
    RegionMask Get(const SkyGroundSelection& selection, uint32_t width, uint32_t height,
        uint32_t sourceHeight, const std::function<bool()>& isCanceled = {})
    {
        if (isCanceled && isCanceled()) throw std::runtime_error("Preview canceled");
        {
            std::lock_guard lock(_mutex);
            for (const auto& entry : _entries)
                if (entry.width == width && entry.height == height && entry.sourceHeight == sourceHeight &&
                    entry.selection == selection) return entry.mask;
        }
        auto mask = RasterizeSkyGroundMask(selection, width, height, sourceHeight, isCanceled);
        if (isCanceled && isCanceled()) throw std::runtime_error("Preview canceled");
        std::lock_guard lock(_mutex);
        if (_entries.size() == 2) _entries.erase(_entries.begin());
        _entries.push_back({selection, width, height, sourceHeight, mask});
        return mask;
    }
};
}
