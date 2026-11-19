#include "WarpWindow.h"
#include "PipelineFrameGeometry.h"
#include "Serializer.h"
#include "MainWindow.h"
#include "ImGuiHelpers.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

WarpWindow::WarpWindow(  )
    : PipelineElementWindow( "Warp" )
{
}

void WarpWindow::DrawPipelineElementControls()
{
    const auto drawControlsLine = [&] (int lineIndex)
    {
        ImGui::Text( "%3d", lineIndex );
        ImGui::SameLine();
        const float pairFieldWidth = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        ImGui::PushItemWidth(std::clamp(pairFieldWidth, 1.0f, ImGui::CalcItemWidth()));
        const std::string xId = "##control_x_" + std::to_string( lineIndex );
        UI::DragFloat( xId, &_settings.controls[lineIndex].x, 0.01f, -2.0f, 2.0f, "Edit x coordinate of the control point", this );
        ImGui::SameLine();
        const std::string yId = "##control_y_" + std::to_string( lineIndex );
        UI::DragFloat( yId, &_settings.controls[lineIndex].y, 0.01f, -2.0f, 2.0f, "Edit y coordinate of the control point", this );
        ImGui::PopItemWidth();
    };
    
    if ( ImGui::CollapsingHeader( "Controls 0-3" ) )
    {
        for ( int i = 0; i < 4; ++i )
            drawControlsLine( i );
    }

    if ( ImGui::CollapsingHeader( "Controls 4-7" ) )
    {
        for ( int i = 4; i < 8; ++i )
            drawControlsLine( i );
    }

    if ( ImGui::CollapsingHeader( "Controls 8-11" ) )
    {
        for ( int i = 8; i < 12; ++i )
            drawControlsLine( i );
    }

    if ( ImGui::CollapsingHeader( "Controls 12-15" ) )
    {
        for ( int i = 12; i < 16; ++i )
            drawControlsLine( i );
    }
}

Expected<PipelineFrame, std::string> WarpWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    auto input = GetInputPreviewFrame(true, fullSize, isCanceled);
    if (!input) return unexpected(input.error());
    return ProcessFrameFromPrimaryInput(*input, 0);
}

PipelineFrame WarpWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
        source.bitmap = DebayerTransform::Debayer(source.bitmap, source.bitmap->GetCameraSettings());
    auto maskSettings = _settings;
    maskSettings.pBgColor = nullptr; // Outside-image coverage is ground (zero).
    return TransformFrameGeometry(source,
        [&](IBitmapPtr bitmap) { return WarpTransform::Warp(bitmap, _settings); },
        [&](IBitmapPtr mask) { return WarpTransform::Warp(mask, maskSettings); });
}

IBitmapPtr WarpWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

void WarpWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _settings, out );
}

bool WarpWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _settings = gui::Deserialize<WarpTransform::Settings>( in, _remainingBytes );
    return true;
}

int WarpWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize()
        + gui::GetSerializedStringSize( _settings );
}

REGISTER_TOOLS_ITEM( WarpWindow );

ACMB_GUI_NAMESPACE_END
