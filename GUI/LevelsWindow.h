#pragma once

#include "PipelineElementWindow.h"
#include "SettingsInterpolationUser.h"
#include <mutex>

#include "./../Transforms/LevelsTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

class LevelsWindow : public PipelineElementWindow, public SettingsInterpolationUser<LevelsTransform>
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

    PipelineFrame ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex) override;
    PipelineFrame ApplyRegionalSettings(PipelineFrame source, LevelsTransform::Settings sky, LevelsTransform::Settings ground);
    void DrawSettingsControls(LevelsTransform::Settings& settings);
    virtual IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t taskNumber = 0 ) override;
    virtual Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled ) override;

    virtual Expected<void, std::string> AutoAdjustLevels();
public:

    LevelsWindow(  );
    virtual void DrawPipelineElementControls() override;
    virtual void Serialize( std::ostream& out ) const override;
    virtual bool Deserialize( std::istream& in ) override;
    virtual int GetSerializedStringSize() const override;

    virtual void OnPreviewedFrameNumberChanged(int number) override;
    virtual void OnKeyframeCommited() override;

    SET_MENU_PARAMS( "\xef\x82\x80", "Levels", "Adjust levels of the image", 9 );

private:
    mutable std::recursive_mutex _settingsMutex;
    bool _editingGround = false;
    bool _hasGroundSettings = false;
    bool IsGroundSettingsActive() const override { return _editingGround && HasInputSkyGroundMask(); }
    Settings GetCurrentSettings() const override {
        std::lock_guard lock(_settingsMutex);
        return IsGroundSettingsActive() ? _groundSettings : _levelsSettings;
    }
    LevelsTransform::Settings _levelsSettings;
    LevelsTransform::Settings _groundSettings = {};
};

ACMB_GUI_NAMESPACE_END
