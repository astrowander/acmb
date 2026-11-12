#pragma once
#include "PipelineFrame.h"
#include "../Registrator/star.h"
#include <functional>
#include <optional>
#include <vector>

namespace acmb::gui
{
struct RegionalStackSettings
{
    StackMode mode = StackMode::Light;
    float threshold = 25;
    int minStarSize = 5;
    int maxStarSize = 25;
};

std::vector<Star> FindStackerStars(const PipelineFrame& frame, const RegionalStackSettings& settings, bool ground,
    std::optional<Rect> area = std::nullopt);

// First frame defines output coordinates and the output sky mask. Each branch
// aligns and accumulates only its own coverage, then the reference mask blends it.
PipelineFrame StackRegionalFrames(size_t count, const std::function<PipelineFrame(size_t)>& readFrame,
    RegionalStackSettings sky, RegionalStackSettings ground,
    const std::function<bool()>& isCanceled = {}, const std::function<void(float)>& progress = {});
}
