#pragma once
#include "PipelineFrame.h"
#include <functional>

namespace acmb::gui
{
struct RegionalStackSettings
{
    StackMode mode = StackMode::Light;
    float threshold = 25;
};

// First frame defines output coordinates and the output sky mask. Each branch
// aligns and accumulates only its own coverage, then the reference mask blends it.
PipelineFrame StackRegionalFrames(size_t count, const std::function<PipelineFrame(size_t)>& readFrame,
    RegionalStackSettings sky, RegionalStackSettings ground,
    const std::function<bool()>& isCanceled = {}, const std::function<void(float)>& progress = {});
}
