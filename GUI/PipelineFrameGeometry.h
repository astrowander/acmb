#pragma once
#include "PipelineFrame.h"

namespace acmb::gui
{
// Geometry operations must use the same mapping for image and mask. Clone the
// mask because the existing bitmap transform API accepts mutable pointers.
template<class TransformImage, class TransformMask>
PipelineFrame TransformFrameGeometry(const PipelineFrame& source, TransformImage imageTransform,
    TransformMask maskTransform)
{
    source.Validate();
    PipelineFrame output{imageTransform(source.bitmap), nullptr};
    if (source.skyMask) output.skyMask = maskTransform(source.skyMask->Clone());
    output.Validate();
    return output;
}

template<class Transform>
PipelineFrame TransformFrameGeometry(const PipelineFrame& source, Transform transform)
{
    return TransformFrameGeometry(source, transform, transform);
}
}
