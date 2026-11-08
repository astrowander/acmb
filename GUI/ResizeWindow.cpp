#include "ResizeWindow.h"
#include "PipelineFrameGeometry.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"
#include "./../Transforms/ResizeTransform.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

ResizeWindow::ResizeWindow(  )
    : PipelineElementWindow( "Resize" )
{
}

void ResizeWindow::DrawPipelineElementControls()
{
    ImGui::Text( "Destination Size" );
    UI::DragInt( "Width", &_dstSize.width, 1.0f, 2, 65535, "Width of the resized image", this );
    UI::DragInt( "Height", &_dstSize.height, 1.0f, 2, 65535, "Height of the resized image", this );
}

PipelineFrame ResizeWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
        source.bitmap = DebayerTransform::Debayer(source.bitmap, source.bitmap->GetCameraSettings());
    return TransformFrameGeometry(source, [&](IBitmapPtr bitmap) { return ResizeTransform::Resize(bitmap, _dstSize); });
}

IBitmapPtr ResizeWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

void ResizeWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _dstSize, out );
}

bool ResizeWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _dstSize = gui::Deserialize<Size>( in, _remainingBytes );
    return true;
}

int ResizeWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + gui::GetSerializedStringSize( _dstSize );
}

Expected<PipelineFrame, std::string> ResizeWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    auto input = GetInputPreviewFrame(true, fullSize, isCanceled);
    if (!input) return unexpected(input.error());
    Size destination = _dstSize;
    if (!fullSize) {
        const auto region = MainWindow::GetInstance().GetImageRegionAvail();
        const Size available{std::max(1, int(region.width)), std::max(1, int(region.height))};
        destination = ResizeTransform::GetSizeWithPreservedRatio(destination, available);
    }
    return TransformFrameGeometry(*input,
        [&](IBitmapPtr bitmap) { return ResizeTransform::Resize(bitmap, destination); });
}

Expected<Size, std::string> ResizeWindow::GetBitmapSize()
{
    return _dstSize;
}

REGISTER_TOOLS_ITEM( ResizeWindow )

ACMB_GUI_NAMESPACE_END
