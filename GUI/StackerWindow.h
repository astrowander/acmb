#pragma once
#include "PipelineElementWindow.h"
#include "RegionalStacker.h"
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class StackerWindow : public PipelineElementWindow
{
    mutable std::recursive_mutex _settingsMutex;
    std::mutex _stackMutex;
    StackMode _stackMode = StackMode::Light;
    StackMode _groundMode = StackMode::LightNoAlign;
    float _groundThreshold = 25;
    bool _hasGroundSettings = false;
    bool _editingGround = false;
    void DrawSettingsControls(StackMode& mode, float& threshold);
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        std::lock_guard lock(_settingsMutex);
        const auto groundMode = _hasGroundSettings ? _groundMode :
            ((_stackMode == StackMode::Light || _stackMode == StackMode::Simple) ? StackMode::LightNoAlign : _stackMode);
        return input == PixelFormat::Bayer16 && (_stackMode != StackMode::DarkOrFlat ||
            (HasInputSkyGroundMask() && groundMode != StackMode::DarkOrFlat)) ? PixelFormat::RGB48 : input;
    }
    float _threshold = 25.0f;

    virtual Expected<PipelineFrame, std::string> RunTask( size_t i ) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr, size_t ) override { return nullptr; }
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;

public:

    StackerWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize(std::ostream& out) const override;
    virtual bool Deserialize(std::istream& in) override;
    virtual int GetSerializedStringSize() const override;

    virtual void ResetTasks() override;

    virtual size_t GetTaskCount(bool update = false) override;

    SET_MENU_PARAMS( "\xef\x97\xbd", "Stack", "Sum up a group of frames to one image", 3 );
};

ACMB_GUI_NAMESPACE_END
