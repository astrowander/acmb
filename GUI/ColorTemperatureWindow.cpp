#include "ColorTemperatureWindow.h"
#include "ImGuiHelpers.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "../Transforms/DebayerTransform.h"

#include <cmath>

ACMB_GUI_NAMESPACE_BEGIN

namespace
{
    bool IsValidTemperature( ColorTemperatureTransform::Settings temperature )
    {
        return std::isfinite( temperature ) && temperature >= ColorTemperatureTransform::minTemperature &&
            temperature <= ColorTemperatureTransform::maxTemperature;
    }
}

ColorTemperatureWindow::ColorTemperatureWindow()
    : PipelineElementWindow( "Color Temperature" )
    , SettingsInterpolationUser( this, ColorTemperatureTransform::neutralTemperature )
{
}

void ColorTemperatureWindow::DrawPipelineElementControls()
{
    bool changed;
    {
        std::lock_guard lock( _settingsMutex );
        changed = UI::DragFloat( "Temperature (K)", &_temperature, 10.0f, ColorTemperatureTransform::minTemperature,
            ColorTemperatureTransform::maxTemperature, "Lower values warm the image. Higher values cool it. 6500 K is neutral.", this );
    }
    // The keyframe panel is disabled when there is only one input frame.
    if ( changed && GetTaskCount() <= 1 )
        InsertOrAssignSettings( 0, GetCurrentSettings() );
}

PixelFormat ColorTemperatureWindow::GetOutputPixelFormat( PixelFormat input ) const
{
    return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
}

ColorTemperatureWindow::Settings ColorTemperatureWindow::GetCurrentSettings() const
{
    std::lock_guard lock( _settingsMutex );
    return _temperature;
}

IBitmapPtr ColorTemperatureWindow::ApplyTemperature( IBitmapPtr source, Settings temperature )
{
    if ( source->GetPixelFormat() == PixelFormat::Bayer16 )
        source = DebayerTransform::Debayer( source, source->GetCameraSettings() );

    return ColorTemperatureTransform::ApplyColorTemperature( source, temperature );
}

IBitmapPtr ColorTemperatureWindow::ProcessBitmapFromPrimaryInput( IBitmapPtr source, size_t taskNumber )
{
    return ApplyTemperature( source, GetInterpolatedSettings( int( taskNumber ) ) );
}

Expected<PipelineFrame, std::string> ColorTemperatureWindow::GeneratePreviewFrame( bool, bool fullSize,
    std::function<bool()> isCanceled )
{
    auto input = GetInputPreviewFrame( true, fullSize, isCanceled );
    if ( !input )
        return unexpected( input.error() );

    try
    {
        return input->WithBitmap( ApplyTemperature( input->bitmap, GetCurrentSettings() ) );
    }
    catch ( const std::exception& error )
    {
        return unexpected( error.what() );
    }
}

void ColorTemperatureWindow::OnPreviewedFrameNumberChanged( int frameNumber )
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged( frameNumber );
    const auto temperature = GetInterpolatedSettings( GetPreviewedFrameNumber() );
    std::lock_guard lock( _settingsMutex );
    _temperature = temperature;
}

void ColorTemperatureWindow::OnKeyframeCommited()
{
    const int frame = GetPreviewedFrameNumber();
    if ( frame >= 0 )
        InsertOrAssignSettings( frame, GetCurrentSettings() );
}

void ColorTemperatureWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( GetCurrentSettings(), out );
    SettingsInterpolationUser::Serialize( out );
}

bool ColorTemperatureWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) || _remainingBytes < int( sizeof( _temperature ) ) )
        return false;

    const bool legacy = _remainingBytes == int( sizeof( int ) );
    const Settings temperature = legacy ? static_cast<Settings>( gui::Deserialize<int>( in, _remainingBytes ) )
                                        : gui::Deserialize<Settings>( in, _remainingBytes );
    if ( !in || !IsValidTemperature( temperature ) )
        return false;

    std::map<int, Settings> keyframes;
    if ( legacy )
        keyframes.emplace( 0, temperature );
    else
    {
        const int count = gui::Deserialize<int>( in, _remainingBytes );
        constexpr int keyframeSize = sizeof( int ) + sizeof( Settings );
        if ( !in || count <= 0 || count > _remainingBytes / keyframeSize || _remainingBytes != count * keyframeSize )
            return false;

        for ( int i = 0; i < count; ++i )
        {
            const int frame = gui::Deserialize<int>( in, _remainingBytes );
            const auto value = gui::Deserialize<Settings>( in, _remainingBytes );
            if ( !in || frame < 0 || !IsValidTemperature( value ) || !keyframes.emplace( frame, value ).second )
                return false;
        }
        if ( !keyframes.contains( 0 ) )
            return false;
    }

    ReplaceKeyframes( std::move( keyframes ) );
    {
        std::lock_guard lock( _settingsMutex );
        _temperature = temperature;
    }
    return true;
}

int ColorTemperatureWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + sizeof( _temperature ) +
        SettingsInterpolationUser::GetSerializedStringSize();
}

REGISTER_TOOLS_ITEM( ColorTemperatureWindow );

ACMB_GUI_NAMESPACE_END
