#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace acmb::gui
{
enum class FeatherFrom : int { Top, Center, Bottom };

struct HorizonPoint { float x, y; bool operator==(const HorizonPoint&) const = default; };

// Normalized coordinates; feather is the full vertical transition width in pixels.
struct SkyGroundSelection
{
    std::vector<HorizonPoint> points{{0.0f, 0.5f}, {1.0f, 0.5f}};
    float featherWidth = 0.0f;
    FeatherFrom featherFrom = FeatherFrom::Center;
    bool operator==(const SkyGroundSelection&) const = default;
    static constexpr float minSpacing = 0.00001f;

    float Height(float x) const
    {
        if (points.empty()) return 0.5f;
        const auto right = std::upper_bound(points.begin(), points.end(), x,
            [](float x, const HorizonPoint& p) { return x < p.x; });
        if (right == points.begin()) return right->y;
        if (right == points.end()) return points.back().y;
        const auto& left = *std::prev(right);
        return left.y + (right->y - left.y) * (x - left.x) / (right->x - left.x);
    }

    // Fraction of the transition above the drawn horizon.
    float FeatherAboveFraction() const
    {
        switch (featherFrom) {
        case FeatherFrom::Top: return 0.0f;
        case FeatherFrom::Bottom: return 1.0f;
        default: return 0.5f;
        }
    }

    float SkyWeightAtHeight(float horizon, float y, float imageHeight) const
    {
        const float distance = (horizon - y) * imageHeight;
        if (featherWidth <= 0) return distance >= 0 ? 1.0f : 0.0f;
        const float t = std::clamp(1.0f - FeatherAboveFraction() + distance / featherWidth, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    float SkyWeight(float x, float y, float imageHeight) const
    {
        return SkyWeightAtHeight(Height(x), y, imageHeight);
    }

    int Add(HorizonPoint p)
    {
        p.x = std::clamp(p.x, 0.0f, 1.0f);
        p.y = std::clamp(p.y, 0.0f, 1.0f);
        auto it = std::lower_bound(points.begin(), points.end(), p.x,
            [](const HorizonPoint& p, float x) { return p.x < x; });
        if ((it != points.end() && it->x - p.x < minSpacing) ||
            (it != points.begin() && p.x - std::prev(it)->x < minSpacing)) return -1;
        const int index = int(it - points.begin());
        points.insert(it, p);
        return index;
    }

    void Move(int index, HorizonPoint p)
    {
        const float lo = index == 0 ? 0.0f : points[index - 1].x + minSpacing;
        const float hi = index + 1 == int(points.size()) ? 1.0f : points[index + 1].x - minSpacing;
        points[index] = {std::clamp(p.x, lo, std::max(lo, hi)), std::clamp(p.y, 0.0f, 1.0f)};
    }

    bool Valid() const
    {
        if (featherFrom != FeatherFrom::Top && featherFrom != FeatherFrom::Center && featherFrom != FeatherFrom::Bottom) return false;
        if (points.size() < 2 || !std::isfinite(featherWidth) || featherWidth < 0) return false;
        for (size_t i = 0; i < points.size(); ++i)
            if (!std::isfinite(points[i].x) || !std::isfinite(points[i].y) ||
                points[i].x < 0 || points[i].x > 1 || points[i].y < 0 || points[i].y > 1 ||
                (i && points[i].x - points[i-1].x < minSpacing * 0.99f)) return false;
        return true;
    }
};
}
