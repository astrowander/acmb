#pragma once
#include "PipelineFrame.h"
#include "../Transforms/LevelsTransform.h"

namespace acmb::gui
{
// Both regional results originate from the same input, then coverage combines them.
IBitmapPtr BlendRegionalResults(IBitmapPtr sky, IBitmapPtr ground, RegionMask mask);

template<class SkyTransform, class GroundTransform>
PipelineFrame ApplyRegionalTransform(const PipelineFrame& source, SkyTransform skyTransform, GroundTransform groundTransform)
{
    source.Validate();
    if (!source.skyMask) return source.WithBitmap(skyTransform(source.bitmap));
    // Some existing transforms modify their input. Neither branch may see the
    // other branch's edits or mutate the shared input/reference frame.
    auto sky = skyTransform(source.bitmap->Clone());
    auto ground = groundTransform(source.bitmap->Clone());
    sky->SetCameraSettings(source.bitmap->GetCameraSettings());
    return source.WithBitmap(BlendRegionalResults(sky, ground, source.skyMask));
}
IBitmapPtr MedianBlurRegion(IBitmapPtr image, RegionMask mask, int radius, bool ground);
LevelsTransform::Settings AutoLevelsForRegion(IBitmapPtr image, RegionMask mask, bool ground, bool adjustChannels);
}
