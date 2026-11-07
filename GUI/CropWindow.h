#pragma once
#include "PipelineElementWindow.h"
#include "SettingsInterpolationUser.h"

#include "./../Transforms/CropTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

class CropWindow : public PipelineElementWindow, public SettingsInterpolationUser<CropTransform>
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

private:
    Settings GetCurrentSettings() const override { return _dstRect; }
    CropTransform::Settings _dstRect = { 0, 0, 10000, 10000 };
    Rect _dragStartRect{};

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t taskNumber) override;
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;
    virtual Expected<Size, std::string> GetBitmapSize() override;

    virtual void DrawOnPreviewImage(ImDrawList* pDrawList, ImVec2 topLeftPos, ImVec2 scale) override;
    bool DrawPreviewInteraction(ImVec2 topLeftPos, ImVec2 previewSize) override;

    virtual void OnInputChanged() override;
public:

    CropWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize(std::ostream& out) const override;
    virtual bool Deserialize(std::istream& in) override;
    virtual int GetSerializedStringSize() const override;

    virtual void OnPreviewedFrameNumberChanged(int val) override;
    virtual void OnKeyframeCommited() override;

    SET_MENU_PARAMS( "\xef\x84\xa5", "Crop", "Crop image to an arbitrary rectangle", 7 );
};

ACMB_GUI_NAMESPACE_END
