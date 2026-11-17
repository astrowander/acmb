#pragma once
#include "FileListUser.h"

ACMB_GUI_NAMESPACE_BEGIN

class FlatFieldWindow : public PipelineElementWindow, public FileListUser
{
    void DrawElementAuxiliaryUi() override { FileListUser::DrawDialogs(); }
    std::atomic<float> _intensity{100.0f};
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;

    virtual void OnSelectedFrameChanged(int idx) override {}
    void OnFileListChanged(int selectedFrame) override;

    virtual std::string GetWindowName() const override;
    virtual std::string GetFileFilters() const;
public:

    FlatFieldWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize(std::ostream& out) const override;
    virtual bool Deserialize(std::istream& in) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x94\xa9", "Flat field", "Divide images on a flat field. By default the flat field is on the top of the tool, and the target images are on the left", 5 );
};

ACMB_GUI_NAMESPACE_END
