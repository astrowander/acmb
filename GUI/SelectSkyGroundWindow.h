#pragma once
#include "PipelineElementWindow.h"
#include "SkyGroundSelection.h"

ACMB_GUI_NAMESPACE_BEGIN
class SelectSkyGroundWindow : public PipelineElementWindow
{
    SkyGroundSelection _selection;
    bool _maskOnly = false;
    bool _showOverlay = true;
    int _selected = -1;
    bool _previewFocused = false;
    IBitmapPtr ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t) override { return source; }
    Expected<IBitmapPtr, std::string> GeneratePreviewBitmap(bool forNextElement, bool fullSize,
        std::function<bool()> isCanceled) override;
public:
    SelectSkyGroundWindow();
    const SkyGroundSelection& GetSelection() const { return _selection; }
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
