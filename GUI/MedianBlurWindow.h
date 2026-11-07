#pragma once
#include "PipelineElementWindow.h"
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class MedianBlurWindow : public PipelineElementWindow
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex) override;
    PipelineFrame ApplyRegionalSettings(PipelineFrame source, float scale);
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;
public:
    MedianBlurWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize( std::ostream& out ) const override;
    virtual bool Deserialize( std::istream& in ) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x97\x80", "Median Blur", "Replace each pixel with the median of its neighbors", 12 );
private:
    mutable std::recursive_mutex _settingsMutex;
    int _radius = 1;
    int _groundRadius = 1;
    bool _hasGroundSettings = false;
    bool _editingGround = false;
};

ACMB_GUI_NAMESPACE_END
