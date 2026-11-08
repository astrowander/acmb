#pragma once
#include "PipelineElementWindow.h"
#include "../Transforms/DeconvTransform.h"
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class DeconvWindow : public PipelineElementWindow
{
public:
    using Settings = DeconvTransform::Settings;

private:
    mutable std::recursive_mutex _settingsMutex;
    Settings _settings;
    bool _pickingBackground = false;
    static PipelineFrame ApplySettings(PipelineFrame source, const Settings& settings);

protected:
    Settings GetCurrentSettings() const;
    Expected<void, std::string> PickBackground(float x, float y);
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override;
    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex) override;
    IBitmapPtr ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex = 0) override;
    Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize,
        std::function<bool()> isCanceled) override;

public:
    DeconvWindow();
    void DrawPipelineElementControls() override;
    bool DrawPreviewInteraction(ImVec2 origin, ImVec2 size) override;
    void Serialize(std::ostream& out) const override;
    bool Deserialize(std::istream& in) override;
    int GetSerializedStringSize() const override;

    SET_MENU_PARAMS("\xef\x81\x9b", "Deconvolution", "Restore star detail using a spatially varying PSF", 18);
};

ACMB_GUI_NAMESPACE_END
