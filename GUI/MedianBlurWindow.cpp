#include "MedianBlurWindow.h"
#include "Serializer.h"
#include "RegionalSettingsUi.h"
#include "RegionalProcessing.h"
#include "MainWindow.h"
#include "ImGuiHelpers.h"

#include "./../Transforms/MedianBlurTransform.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

MedianBlurWindow::MedianBlurWindow(  )
: PipelineElementWindow( "Median Blur" )
{
}

void MedianBlurWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_settingsMutex);
    const bool hasMask = HasInputSkyGroundMask();
    if (hasMask && !_hasGroundSettings) { _groundRadius = _radius; _hasGroundSettings = true; }
    DrawRegionalSettings(hasMask, _editingGround, [&](bool ground) {
        UI::DragInt("Radius", ground ? &_groundRadius : &_radius, 1, 1, 100, "Radius of the median blur", this);
    });
}

PipelineFrame MedianBlurWindow::ApplyRegionalSettings(PipelineFrame source, float scale)
{
    source.Validate();
    int skyRadius, groundRadius;
    { std::lock_guard lock(_settingsMutex);
        skyRadius = int(_radius * scale + 0.5f);
        groundRadius = int((_hasGroundSettings ? _groundRadius : _radius) * scale + 0.5f);
    }
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16) {
        const auto camera = source.bitmap->GetCameraSettings();
        source.bitmap = DebayerTransform::Debayer(source.bitmap, camera);
        source.bitmap->SetCameraSettings(camera);
    }
    if (!source.skyMask)
        return source.WithBitmap(MedianBlurTransform::MedianBlur(source.bitmap, 2*skyRadius+1));
    auto sky = MedianBlurRegion(source.bitmap, source.skyMask, skyRadius, false);
    auto ground = MedianBlurRegion(source.bitmap, source.skyMask, groundRadius, true);
    return source.WithBitmap(BlendRegionalResults(sky,ground,source.skyMask));
}

Expected<PipelineFrame, std::string> MedianBlurWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    auto input = GetInputPreviewFrame(true,fullSize,isCanceled);
    if (!input) return unexpected(input.error());
    const Size preview{int(input->bitmap->GetWidth()),int(input->bitmap->GetHeight())};
    const Size original = GetBitmapSize().value_or(preview);
    const float scale = std::min(float(preview.width)/original.width,float(preview.height)/original.height);
    return ApplyRegionalSettings(*input,scale);
}

PipelineFrame MedianBlurWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    return ApplyRegionalSettings(source,1);
}

IBitmapPtr MedianBlurWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source,nullptr},frameIndex).bitmap;
}

void MedianBlurWindow::Serialize( std::ostream& out ) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _radius, out );
    gui::Serialize(_hasGroundSettings, out);
    gui::Serialize(_groundRadius, out);
}

bool MedianBlurWindow::Deserialize( std::istream& in )
{
    std::lock_guard lock(_settingsMutex);
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _radius = gui::Deserialize<int>( in, _remainingBytes );
    _groundRadius = _radius;
    _hasGroundSettings = false;
    if (_remainingBytes > 0) {
        _hasGroundSettings = gui::Deserialize<bool>(in, _remainingBytes);
        _groundRadius = gui::Deserialize<int>(in, _remainingBytes);
    }
    return true;
}

int MedianBlurWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize()
        + gui::GetSerializedStringSize( _radius ) + sizeof(bool) + sizeof(int);
}

REGISTER_TOOLS_ITEM( MedianBlurWindow );

ACMB_GUI_NAMESPACE_END