#include "SaturationWindow.h"
#include "Serializer.h"
#include "RegionalSettingsUi.h"
#include "RegionalProcessing.h"
#include "MainWindow.h"
#include "ImGuiHelpers.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

SaturationWindow::SaturationWindow(  )
: PipelineElementWindow( "Saturation" )
, SettingsInterpolationUser<SaturationTransform>(this, 1.0f)
{
}

void SaturationWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_settingsMutex);
    const bool hasMask = HasInputSkyGroundMask();
    if (hasMask && !_hasGroundSettings) {
        _groundSettings = _saturationSettings;
        InitializeGroundKeyframes();
        _hasGroundSettings = true;
    }
    DrawRegionalSettings(hasMask, _editingGround, [&](bool ground) {
        DrawSettingsControls(ground ? _groundSettings : _saturationSettings);
    });
}

void SaturationWindow::DrawSettingsControls(SaturationTransform::Settings& settings)
{
    UI::DragFloat( "Saturation", &settings, 0.01f, 0.0f, 4.0f, "Saturation factor", this );
}

Expected<PipelineFrame, std::string> SaturationWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    auto input = GetInputPreviewFrame(true, fullSize, isCanceled);
    if (!input) return unexpected(input.error());
    SaturationTransform::Settings sky, ground;
    { std::lock_guard lock(_settingsMutex); sky = _saturationSettings; ground = _hasGroundSettings ? _groundSettings : sky; }
    return ApplyRegionalSettings(*input, sky, ground);
}

PipelineFrame SaturationWindow::ApplyRegionalSettings(PipelineFrame source, SaturationTransform::Settings sky, SaturationTransform::Settings ground)
{
    source.Validate();
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16) {
        const auto camera = source.bitmap->GetCameraSettings();
        source.bitmap = DebayerTransform::Debayer(source.bitmap, camera);
        source.bitmap->SetCameraSettings(camera);
    }
    return ApplyRegionalTransform(source,
        [&](IBitmapPtr bitmap) { return SaturationTransform::Saturate(bitmap, sky); },
        [&](IBitmapPtr bitmap) { return SaturationTransform::Saturate(bitmap, ground); });
}

PipelineFrame SaturationWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex)
{
    bool hasGround;
    { std::lock_guard lock(_settingsMutex); hasGround = _hasGroundSettings; }
    const auto sky = GetInterpolatedSettings(int(frameIndex));
    return ApplyRegionalSettings(source, sky, hasGround ? GetGroundInterpolatedSettings(int(frameIndex)) : sky);
}

IBitmapPtr SaturationWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

void SaturationWindow::OnPreviewedFrameNumberChanged(int val)
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged(val);
    std::lock_guard lock(_settingsMutex);
    _saturationSettings = GetInterpolatedSettings(GetPreviewedFrameNumber());
    if (_hasGroundSettings) _groundSettings = GetGroundInterpolatedSettings(GetPreviewedFrameNumber());
}

void SaturationWindow::OnKeyframeCommited()
{
    std::lock_guard lock(_settingsMutex);
    if (IsGroundSettingsActive()) InsertOrAssignGroundSettings(GetPreviewedFrameNumber(), _groundSettings);
    else InsertOrAssignSettings(GetPreviewedFrameNumber(), _saturationSettings);
}

void SaturationWindow::Serialize( std::ostream& out ) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _saturationSettings, out );
    SettingsInterpolationUser<SaturationTransform>::Serialize(out);
    gui::Serialize(_hasGroundSettings, out);
    gui::Serialize(_groundSettings, out);
    SerializeGroundKeyframes(out);
}

bool SaturationWindow::Deserialize( std::istream& in )
{
    std::lock_guard lock(_settingsMutex);
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _saturationSettings = gui::Deserialize<float>( in, _remainingBytes );
    SettingsInterpolationUser<SaturationTransform>::Deserialize(in, _remainingBytes);
    _groundSettings = _saturationSettings;
    InitializeGroundKeyframes();
    _hasGroundSettings = false;
    if (_remainingBytes > 0) {
        _hasGroundSettings = gui::Deserialize<bool>(in, _remainingBytes);
        _groundSettings = gui::Deserialize<SaturationTransform::Settings>(in, _remainingBytes);
        DeserializeGroundKeyframes(in, _remainingBytes);
    }
    return true;
}

int SaturationWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize() 
    + gui::GetSerializedStringSize( _saturationSettings )
    + SettingsInterpolationUser<SaturationTransform>::GetSerializedStringSize()
    + sizeof(bool) + gui::GetSerializedStringSize(_groundSettings) + GetGroundKeyframesSerializedSize();
}

REGISTER_TOOLS_ITEM( SaturationWindow );

ACMB_GUI_NAMESPACE_END
