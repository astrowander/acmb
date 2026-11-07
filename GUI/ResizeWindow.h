#pragma once
#include "PipelineElementWindow.h"

ACMB_GUI_NAMESPACE_BEGIN

class ResizeWindow : public PipelineElementWindow
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

    Size _dstSize = { 1920, 1080 };

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t taskNumber) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;
    virtual Expected<Size, std::string> GetBitmapSize() override;
public:

    ResizeWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize(std::ostream& out) const override;
    virtual bool Deserialize(std::istream& in) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x90\xa4", "Resize", "Choose image to arbitrary size", 6 );
};

ACMB_GUI_NAMESPACE_END
