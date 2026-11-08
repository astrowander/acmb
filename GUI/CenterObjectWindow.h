#pragma once
#include "PipelineElementWindow.h"

ACMB_GUI_NAMESPACE_BEGIN

class CenterObjectWindow : public PipelineElementWindow
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

    Size _dstSize;
    Expected<Size, std::string> GetBitmapSize() override { return _dstSize; }
    float _threshold = 25.0f;

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t taskNumber) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;

public:

    CenterObjectWindow();
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize( std::ostream& out ) const override;
    virtual bool Deserialize( std::istream& in ) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x81\x9b", "Centering", "Move image of the object to the center and crop it", 11 );
};

ACMB_GUI_NAMESPACE_END
