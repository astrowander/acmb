#pragma once

#include "PipelineElementWindow.h"
#include "SettingsInterpolationUser.h"

#include "./../Transforms/LevelsTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

class LevelsWindow : public PipelineElementWindow, public SettingsInterpolationUser<LevelsTransform>
{
    PixelFormat GetOutputPixelFormat(PixelFormat input) const override
    {
        return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
    }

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
    Settings GetCurrentSettings() const override { return _levelsSettings; }
    LevelsTransform::Settings _levelsSettings;
};

ACMB_GUI_NAMESPACE_END
