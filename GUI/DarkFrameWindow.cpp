#include "DarkFrameWindow.h"
#include "DarkFrameAdjustment.h"
#include "MainWindow.h"
#include "Serializer.h"

#include "./../Codecs/imagedecoder.h"
#include "../Transforms/BitmapSubtractor.h"
#include "../Transforms/HistogramBuilder.h"

#include "ImGuiHelpers.h"

ACMB_GUI_NAMESPACE_BEGIN

DarkFrameWindow::DarkFrameWindow(  )
: PipelineElementWindow( "Subtract Dark Frame" )
, FileListUser(this)
{
}

void DarkFrameWindow::DrawPipelineElementControls()
{
    UI::DragFloat( "Multiplier", &_multiplier, 0.001f, 0.2f, 5.0f, "Each pixel of the dark frame will be multiplied by this factor before subtracting", this );
    UI::Button( "Adjust Multiplier", { -1, 0 }, [&]
    {
        auto& mainWindow = MainWindow::GetInstance( FontRegistry::Instance() );
        AdjustDarkFrameMultiplier(mainWindow, GetInput(), FileListUser::GetTotalFrameCount(),
            [&] { return FileListUser::ReadFrame(0); },
            BitmapSubtractor::AutoAdjustMultiplier, _multiplier, _error, _showError);
    }, "Calculate appropriate multiplier automatically", this );
    
    ImGui::Separator();
    if ( ImGui::CollapsingHeader( "List of Dark Frames" ) )
    {
        FileListUser::DrawControls();
    }
}

IBitmapPtr DarkFrameWindow::ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t )
{
    return BitmapSubtractor::Subtract( pSource, { .pBitmapToSubtract = FileListUser::GetBitmapOfStackedFrames(), .multiplier = _multiplier});
}

void DarkFrameWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    FileListUser::Serialize( out );
    gui::Serialize( _multiplier, out );
    SerializeFileOrder(out);
}

std::string DarkFrameWindow::GetWindowName() const
{
    return _name;
}

std::string DarkFrameWindow::GetFileFilters() const
{
    return ImageDecoder::GetFilters();
}

int DarkFrameWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() + FileListUser::GetSerializedStringSize() + gui::GetSerializedStringSize( _multiplier ) + sizeof(uint8_t);
}

bool DarkFrameWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    if ( !FileListUser::Deserialize(in, _remainingBytes) ) return false;
    _multiplier = gui::Deserialize<float>( in, _remainingBytes );
    DeserializeFileOrder(in, _remainingBytes);
    return true;
}

Expected<PipelineFrame, std::string> DarkFrameWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInputBitmapOrErr = GetInputPreviewFrame(true, fullSize, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    auto pInputBitmap = pInputBitmapOrErr->bitmap;
    
    auto pDarkFrameOrErr = FileListUser::ReadFramePreview(0, { int( pInputBitmap->GetWidth() ), int( pInputBitmap->GetHeight() ) } );
    if ( !pDarkFrameOrErr )
        return unexpected(pDarkFrameOrErr.error());

    auto pDarkFrame = pDarkFrameOrErr.value()->Clone();

    return pInputBitmapOrErr->WithBitmap(BitmapSubtractor::Subtract( pInputBitmap, {.pBitmapToSubtract = pDarkFrame, .multiplier = _multiplier}));
}

REGISTER_TOOLS_ITEM( DarkFrameWindow )

ACMB_GUI_NAMESPACE_END
