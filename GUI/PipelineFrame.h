#pragma once
#include "../Core/bitmap.h"

namespace acmb::gui
{
// A mask is coverage, not image intensity: Gray16, 0 = ground, 65535 = sky.
// Published masks are immutable and may be shared by photometric operations.
using RegionMask = std::shared_ptr<const IBitmap>;

struct PipelineFrame
{
    IBitmapPtr bitmap;
    RegionMask skyMask;

    void Validate() const
    {
        if (skyMask && (!bitmap || skyMask->GetPixelFormat() != PixelFormat::Gray16 ||
            skyMask->GetWidth() != bitmap->GetWidth() || skyMask->GetHeight() != bitmap->GetHeight()))
            throw std::invalid_argument("Sky mask must be Gray16 and match the image dimensions");
    }

    PipelineFrame WithBitmap(IBitmapPtr output) const
    {
        if (output && bitmap && !output->GetCameraSettings())
            output->SetCameraSettings(bitmap->GetCameraSettings());
        PipelineFrame result{output, output ? skyMask : nullptr};
        result.Validate();
        return result;
    }

    PipelineFrame CloneImage() const { return WithBitmap(bitmap ? bitmap->Clone() : nullptr); }
};
}
