#pragma once

#include "FileListUser.h"

ACMB_NAMESPACE_BEGIN
class ImageDecoder;
ACMB_NAMESPACE_END

ACMB_GUI_NAMESPACE_BEGIN

class ImageReaderWindow : public PipelineElementWindow, public FileListUser
{
    void DrawElementAuxiliaryUi() override { FileListUser::DrawDialogs(); }
    Expected<PipelineFrame, std::string> RunTask(size_t i, const TaskContext& context) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr, size_t ) override { return nullptr; }

    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;
    virtual Expected<Size, std::string> GetBitmapSize() override;
    Expected<ImageParams, std::string> GetImageParams() override { return GetFrameParams(_currentFrameIdx); }

    virtual void OnSelectedFrameChanged(int idx) override;

    virtual std::string GetWindowName() const override;
    virtual std::string GetFileFilters() const;

    virtual int GetPreviewedFrameNumber() const override
    { 
        return _currentFrameIdx;
    }

    virtual void SetPreviewedFrameNumber( int val ) override
    {
        if ( val >= 0 && val < GetTotalFrameCount() )
        {
            _currentFrameIdx = val;
        }
    }

public:
    ImageReaderWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize(std::ostream& out) const override;
    virtual bool Deserialize(std::istream& in) override;
    virtual int GetSerializedStringSize() const override;
    virtual size_t GetTaskCount(bool update = false) override;

    virtual void ResetTasks() override;

    void OnFileListChanged();
    void OnFileListChanged(int selectedFrame) override;

    std::string GetTaskName( size_t taskNumber ) const override;

    SET_MENU_PARAMS( "\xef\x87\x85", "Import", "Choose images to import and pass them to another tools", 1 );
};

ACMB_GUI_NAMESPACE_END
