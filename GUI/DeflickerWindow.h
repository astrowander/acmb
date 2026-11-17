#pragma once
#include "PipelineElementWindow.h"

ACMB_GUI_NAMESPACE_BEGIN

class DeflickerWindow : public PipelineElementWindow
{
    int _framesPerChunk = 10;
    int _iterations = 3;
    std::vector<IBitmapPtr> _bitmaps;
    std::vector<RegionMask> _masks;

    Expected<PipelineFrame, std::string> RunTask(size_t i, const TaskContext& context) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr, size_t ) override {
        return nullptr;
    }
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;

public:

    DeflickerWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize( std::ostream& out ) const override;
    virtual bool Deserialize( std::istream& in ) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x89\x8e", "Deflicker", "Remove flickering from the images", 16);
};

ACMB_GUI_NAMESPACE_END
