#pragma once
#include "PipelineElementWindow.h"
#include "SettingsInterpolationUser.h"
#include "../Transforms/DeconvTransform.h"
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class DeconvWindow : public PipelineElementWindow, public SettingsInterpolationUser<DeconvTransform>
{
    mutable std::recursive_mutex _settingsMutex;
    Settings _settings;
    static PipelineFrame ApplySettings(PipelineFrame source, const Settings& settings);

protected:
    Settings GetCurrentSettings() const override;
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override;
    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex) override;
    IBitmapPtr ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex = 0) override;
    Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize,
        std::function<bool()> isCanceled) override;

public:
    DeconvWindow();
    void DrawPipelineElementControls() override;
    void OnPreviewedFrameNumberChanged(int value) override;
    void OnKeyframeCommited() override;
    void Serialize(std::ostream& out) const override;
    bool Deserialize(std::istream& in) override;
    int GetSerializedStringSize() const override;

    SET_MENU_PARAMS("\xef\x81\x9b", "Deconvolution", "Restore star detail using a spatially varying PSF", 18);
};

ACMB_GUI_NAMESPACE_END
