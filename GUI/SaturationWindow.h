#pragma once
#include "PipelineElementWindow.h"
#include "SettingsInterpolationUser.h"
#include <mutex>

#include "./../Transforms/SaturationTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

class SaturationWindow : public PipelineElementWindow, public SettingsInterpolationUser<SaturationTransform>
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex) override;
    PipelineFrame ApplyRegionalSettings(PipelineFrame source, SaturationTransform::Settings sky, SaturationTransform::Settings ground);
    void DrawSettingsControls(SaturationTransform::Settings& settings);
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;
public:
    SaturationWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize( std::ostream& out ) const override;
    virtual bool Deserialize( std::istream& in ) override;
    virtual int GetSerializedStringSize() const override;

    SET_MENU_PARAMS( "\xef\x81\x82", "Saturation", "Adjust saturation of the image", 10 );

    virtual void OnPreviewedFrameNumberChanged(int number) override;
    virtual void OnKeyframeCommited() override;

private:
    mutable std::recursive_mutex _settingsMutex;
    bool _editingGround = false;
    bool _hasGroundSettings = false;
    bool IsGroundSettingsActive() const override { return _editingGround && HasInputSkyGroundMask(); }
    Settings GetCurrentSettings() const override {
        std::lock_guard lock(_settingsMutex);
        return IsGroundSettingsActive() ? _groundSettings : _saturationSettings;
    }
    SaturationTransform::Settings _saturationSettings = 1.0f;
    SaturationTransform::Settings _groundSettings = 1.0f;
};

ACMB_GUI_NAMESPACE_END
