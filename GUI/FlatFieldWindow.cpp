#include "FlatFieldWindow.h"
#include "MainWindow.h"
#include "PipelineFrameGeometry.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"

#include "./../Codecs/imagedecoder.h"
#include "./../Transforms/BitmapDivisor.h"
#include "./../Transforms/Converter.h"
#include "./../Transforms/ResizeTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

FlatFieldWindow::FlatFieldWindow(  )
    : PipelineElementWindow( "Apply Flat Field" )
    , FileListUser(this)
{
}

void FlatFieldWindow::DrawPipelineElementControls()
{
    auto intensity = _intensity.load();
    if (UI::DragFloat("Intensity", &intensity, 0.1f, 0.0f, 500.0f, "The effect of the instrument can be weakened or enhanced. The default value is 100 percent", this))
        _intensity.store(intensity);
    ImGui::Separator();
    if ( ImGui::CollapsingHeader( "List of Flat Frames" ) )
    {
        FileListUser::DrawControls();
    }
}

IBitmapPtr FlatFieldWindow::ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t )
{
    const auto intensity = _intensity.load();
    auto flat = FileListUser::GetBitmapOfStackedFrames();
    if (!flat)
        throw std::invalid_argument("No flat frames selected");
    return BitmapDivisor::Divide(pSource, {.pDivisor = flat, .intensity = intensity});
}

void FlatFieldWindow::OnFileListChanged(int selectedFrame)
{
    FileListUser::OnFileListChanged(selectedFrame);
    ResetPreview(PropagationDir::Forward);
}

void FlatFieldWindow::Serialize(std::ostream& out) const
{
    PipelineElementWindow::Serialize(out);
    FileListUser::Serialize(out);
    gui::Serialize(_intensity.load(), out);
    SerializeFileOrder(out);
}

bool FlatFieldWindow::Deserialize(std::istream& in)
{
    PipelineElementWindow::Deserialize(in);
    FileListUser::Deserialize(in, _remainingBytes);
    _intensity = gui::Deserialize<float>(in, _remainingBytes);
    DeserializeFileOrder(in, _remainingBytes);
    ResetPreview(PropagationDir::Forward);
    return true;
}

int FlatFieldWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + sizeof(float) + FileListUser::GetSerializedStringSize() + sizeof(uint8_t);
}

Expected<PipelineFrame, std::string> FlatFieldWindow::GeneratePreviewFrame(bool, bool fullSize, std::function<bool()> isCanceled)
{
    auto input = GetInput();
    if (!input)
        return unexpected("No primary input connected");

    // A stack has one output task even when a different source frame is selected.
    const int taskNumber = input->GetTaskCount() == 1 ? 0 : GetPreviewedFrameNumber();
    auto source = input->GetNativePreviewFrame(taskNumber, isCanceled);
    if (!source)
        return unexpected(source.error());

    try
    {
        auto corrected = ProcessFrameFromPrimaryInput(*source, size_t(taskNumber));
        if (isCanceled && isCanceled())
            return unexpected("Preview generation cancelled");
        if (corrected.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
            corrected = corrected.WithBitmap(Converter::Convert(corrected.bitmap, PixelFormat::RGB48));
        if (fullSize)
            return corrected;

        const auto region = MainWindow::GetInstance().GetImageRegionAvail();
        const Size available{std::max(1, int(region.width)), std::max(1, int(region.height))};
        const Size size{int(corrected.bitmap->GetWidth()), int(corrected.bitmap->GetHeight())};
        if (size.width <= available.width && size.height <= available.height)
            return corrected;
        const auto target = ResizeTransform::GetSizeWithPreservedRatio(size, available);
        return TransformFrameGeometry(corrected, [&](IBitmapPtr bitmap) {
            return ResizeTransform::Resize(bitmap, target);
        });
    }
    catch (const std::exception& error)
    {
        return unexpected(error.what());
    }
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
