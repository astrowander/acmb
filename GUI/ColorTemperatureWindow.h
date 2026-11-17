#pragma once
#include "SettingsInterpolationUser.h"
#include "../Transforms/ColorTemperatureTransform.h"

#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class ColorTemperatureWindow final : public PipelineElementWindow, public SettingsInterpolationUser<ColorTemperatureTransform>
{
public:
    ColorTemperatureWindow();

    void DrawPipelineElementControls() override;
    void Serialize( std::ostream& out ) const override;
    bool Deserialize( std::istream& in ) override;
    int GetSerializedStringSize() const override;
    void OnPreviewedFrameNumberChanged( int frameNumber ) override;
    void OnKeyframeCommited() override;

    SET_MENU_PARAMS( "\xef\x8b\x89", "Color Temperature", "Warm or cool the image", 19 );

private:
    Settings GetCurrentSettings() const override;
    static IBitmapPtr ApplyTemperature( IBitmapPtr source, Settings temperature );
    PixelFormat GetOutputPixelFormat( PixelFormat input ) const override;
    IBitmapPtr ProcessBitmapFromPrimaryInput( IBitmapPtr source, size_t taskNumber ) override;
    Expected<PipelineFrame, std::string> GeneratePreviewFrame( bool forNextElement, bool fullSize,
        std::function<bool()> isCanceled ) override;

    mutable std::mutex _settingsMutex;
    Settings _temperature = ColorTemperatureTransform::neutralTemperature;
};

ACMB_GUI_NAMESPACE_END
