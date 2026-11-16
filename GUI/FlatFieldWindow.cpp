#include "FlatFieldWindow.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"

#include "./../Codecs/imagedecoder.h"
#include "./../Transforms/BitmapDivisor.h"

ACMB_GUI_NAMESPACE_BEGIN

FlatFieldWindow::FlatFieldWindow(  )
    : PipelineElementWindow( "Apply Flat Field" )
    , FileListUser(this)
{
}

void FlatFieldWindow::DrawPipelineElementControls()
{
    UI::DragFloat( "Intensity", &_intensity, 0.1f, 0.0f, 500.0f, "The effect of the instrument can be weakened or enhanced. The default value is 100 percent", this );
    ImGui::Separator();
    if ( ImGui::CollapsingHeader( "List of Flat Frames" ) )
    {
        FileListUser::DrawControls();
    }
}

IBitmapPtr FlatFieldWindow::ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t )
{
    return BitmapDivisor::Divide( pSource, { .pDivisor = FileListUser::GetBitmapOfStackedFrames(), .intensity = _intensity } );
}

void FlatFieldWindow::Serialize(std::ostream& out) const
{
    PipelineElementWindow::Serialize(out);
    FileListUser::Serialize(out);
    gui::Serialize(_intensity, out);
    SerializeFileOrder(out);
}

bool FlatFieldWindow::Deserialize(std::istream& in)
{
    PipelineElementWindow::Deserialize(in);
    FileListUser::Deserialize(in, _remainingBytes);
    _intensity = gui::Deserialize<float>(in, _remainingBytes);
    DeserializeFileOrder(in, _remainingBytes);
    return true;
}

int FlatFieldWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + gui::GetSerializedStringSize( _intensity ) + FileListUser::GetSerializedStringSize() + sizeof(uint8_t);
}

Expected<PipelineFrame, std::string> FlatFieldWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInputBitmapOrErr = GetInputPreviewFrame(true, fullSize, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    auto pInputBitmap = pInputBitmapOrErr->bitmap;

    auto pSecondaryInputBitmapOrErr = FileListUser::ReadFramePreview(0, { int(pInputBitmap->GetWidth()), int(pInputBitmap->GetHeight()) });
    if ( !pSecondaryInputBitmapOrErr )
        return unexpected(pSecondaryInputBitmapOrErr.error());

    auto pSecondaryInputBitmap = pSecondaryInputBitmapOrErr.value()->Clone();

    // Preview decoders have already debayered and scaled RGB pixels. Full-size
    // previews can still carry RAW camera settings, unlike resized previews.
    // Do not apply RAW black levels, channel multipliers or sensor clipping to
    // these RGB values a second time during flat-field correction.
    const auto camera = pInputBitmap->GetCameraSettings();
    if (GetColorSpace(pInputBitmap->GetPixelFormat()) == ColorSpace::RGB)
        pInputBitmap->SetCameraSettings(nullptr);
    auto corrected = BitmapDivisor::Divide(pInputBitmap,
        { .pDivisor = pSecondaryInputBitmap, .intensity = _intensity });
    corrected->SetCameraSettings(camera);
    return pInputBitmapOrErr->WithBitmap(corrected);
}

std::string FlatFieldWindow::GetWindowName() const
{
    return _name;
}

std::string FlatFieldWindow::GetFileFilters() const
{
    return ImageDecoder::GetFilters();
}

REGISTER_TOOLS_ITEM( FlatFieldWindow );

ACMB_GUI_NAMESPACE_END
