#include "CenterObjectWindow.h"
#include "PipelineFrameGeometry.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"
#include "./../Transforms/CenterObjectTransform.h"
#include "./../Transforms/DebayerTransform.h"
#include "../Transforms/CropTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

CenterObjectWindow::CenterObjectWindow()
    : PipelineElementWindow( "Center Object" )
{
}

void CenterObjectWindow::DrawPipelineElementControls()
{
    UI::DragFloat( "Threshold", &_threshold, 0.1f, 0.0f, 500.0f, "Threshold for object detecting" );
    UI::DragInt( "Crop Width", &_dstSize.width, 1.0f, 1, 65535, "Width of the cropped image" );
    UI::DragInt( "Crop Height", &_dstSize.height, 1.0f, 1, 65535, "Height of the cropped image" );
}

PipelineFrame CenterObjectWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    source.Validate();
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
        source.bitmap = DebayerTransform::Debayer(source.bitmap, source.bitmap->GetCameraSettings());
    const auto transform = CenterObjectTransform::Create(source.bitmap, {.dstSize = _dstSize, .threshold = _threshold});
    PipelineFrame output{transform->RunAndGetBitmap(), nullptr};
    if (source.skyMask)
        output.skyMask = CropTransform::CropAndFill(source.skyMask->Clone(), transform->GetCropRect(),
            IColor::MakeGray16(uint16_t(0)));
    output.Validate();
    return output;
}

IBitmapPtr CenterObjectWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

void CenterObjectWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _dstSize, out );
    gui::Serialize( _threshold, out );
}

bool CenterObjectWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _dstSize = gui::Deserialize<Size>( in, _remainingBytes );
    _threshold = gui::Deserialize<float>( in, _remainingBytes );
    return true;
}

int CenterObjectWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + gui::GetSerializedStringSize( _dstSize ) + gui::GetSerializedStringSize( _threshold );
}

Expected<PipelineFrame, std::string> CenterObjectWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInputBitmapOrErr = GetInputPreviewFrame(true, true, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    return ProcessFrameFromPrimaryInput(*pInputBitmapOrErr, 0);
}

REGISTER_TOOLS_ITEM( CenterObjectWindow );

ACMB_GUI_NAMESPACE_END