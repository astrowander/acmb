#pragma once
#include "PipelineElementWindow.h"
#include "SkyGroundMask.h"

ACMB_GUI_NAMESPACE_BEGIN
class SelectSkyGroundWindow : public PipelineElementWindow
{
    mutable std::recursive_mutex _selectionMutex;
    SkyGroundSelection _selection;
    SkyGroundMaskCache _maskCache;
    bool _maskOnly = false;
    bool _showOverlay = true;
    int _selected = -1;
    bool _previewFocused = false;
    IBitmapPtr GetPreviewDisplayBitmap(const PipelineFrame& frame) const override;
    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t) override;
    IBitmapPtr ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t) override { return source; }
    Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize,
        std::function<bool()> isCanceled) override;
public:
    SelectSkyGroundWindow();
    bool HasSkyGroundMask() const override { return true; }
    SkyGroundSelection GetSelection() const { std::lock_guard lock(_selectionMutex); return _selection; }
    void DrawPipelineElementControls() override;
    void DrawOnPreviewImage(ImDrawList*, ImVec2, ImVec2) override;
    bool HasPreviewKeyboardFocus() const override { return _previewFocused; }
    bool DrawPreviewInteraction(ImVec2, ImVec2) override;
    void Serialize(std::ostream&) const override;
    bool Deserialize(std::istream&) override;
    int GetSerializedStringSize() const override;
    SET_MENU_PARAMS("\xef\x81\x82", "Select Sky/Ground", "Draw a horizon separating sky and ground", 17);
};
ACMB_GUI_NAMESPACE_END
