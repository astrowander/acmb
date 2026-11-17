#pragma once
#include "PipelineElementWindow.h"
#include "RegionalStacker.h"
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class StackerWindow : public PipelineElementWindow
{
    mutable std::recursive_mutex _settingsMutex;
    std::mutex _stackMutex;
    RegionalStackSettings _skySettings;
    RegionalStackSettings _groundSettings{StackMode::LightNoAlign};
    bool _hasGroundSettings = false;
    bool _editingGround = false;
    bool _useStarProbeArea = false;
    bool _highlightFoundStars = false;
    Rect _starProbeArea{0, 0, 65535, 65535};
    Rect _starProbeDragStart;
    AsyncWorker _starProbe;
    std::shared_ptr<PreviewCacheGeneration> _probeGeneration;
    struct StarProbeResult
    {
        Size imageSize;
        std::vector<Star> stars;
    };
    std::shared_ptr<StarProbeResult> _probeResult;
    bool _probeGround = false;

    RegionalStackSettings GetGroundSettings() const;
    void DrawSettingsControls(RegionalStackSettings& settings, bool ground);
    void DrawStarProbe(const RegionalStackSettings& settings, bool ground);
    bool HasCurrentStarProbe() const;
    bool HasStarAlignment() const;
    bool IsStarProbeAreaVisible() const;
    void DrawOnPreviewImage(ImDrawList* drawList, ImVec2 topLeft, ImVec2 previewSize) override;
    bool DrawPreviewInteraction(ImVec2 topLeft, ImVec2 previewSize) override;
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        std::lock_guard lock(_settingsMutex);
        return input == PixelFormat::Bayer16 && (_skySettings.mode != StackMode::DarkOrFlat ||
            (HasInputSkyGroundMask() && GetGroundSettings().mode != StackMode::DarkOrFlat)) ? PixelFormat::RGB48 : input;
    }

    Expected<PipelineFrame, std::string> RunTask(size_t i, const TaskContext& context) override;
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
