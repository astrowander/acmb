#include "DeflickerWindow.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"

#include "./../Transforms/DeflickerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

DeflickerWindow::DeflickerWindow(  )
: PipelineElementWindow( "Deflicker" )
{
}

void DeflickerWindow::DrawPipelineElementControls()
{
    ImGui::Text( "Frames per Chunk:" );
    UI::DragInt( "##Frames per Chunk", &_framesPerChunk, 1.0f, 1, 100, "Number of frames per chunk", this );
}

Expected<PipelineFrame, std::string> DeflickerWindow::RunTask(size_t i, const TaskContext& context)
{
    auto pInput = GetInput();
    if ( !pInput )
        return unexpected( "No primary input for the'" + _name + "' element" );

    const auto count = pInput->GetTaskCount();
    if (i >= count)
        return unexpected("No frame selected");

    const auto chunkSize = size_t(std::max(1, _framesPerChunk));
    const auto offset = i % chunkSize;
    if (!context.reportProgress || offset == 0)
    {
        const auto start = i - offset;
        const auto length = std::min(chunkSize, count - start);
        std::vector<IBitmapPtr> bitmaps(length);
        std::vector<RegionMask> masks(length);
        for (size_t j = 0; j < length; ++j)
        {
            auto pBitmap = context.Evaluate(*pInput, start + j);
            if ( !pBitmap )
                return unexpected( pBitmap.error() );

            bitmaps[j] = pBitmap->bitmap;
            masks[j] = pBitmap->skyMask;
        }

        DeflickerTransform::Deflicker({.bitmaps = bitmaps, .iterations = _iterations});
        if (!context.reportProgress)
            return PipelineFrame{bitmaps[offset], masks[offset]};
        _bitmaps = std::move(bitmaps);
        _masks = std::move(masks);
    }

    return PipelineFrame{_bitmaps[offset], _masks[offset]};
}

void DeflickerWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _framesPerChunk, out );
}

bool DeflickerWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _framesPerChunk = gui::Deserialize<int>( in, _remainingBytes );
    return true;
}

int DeflickerWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize()
        + gui::GetSerializedStringSize( _framesPerChunk );
}

Expected<PipelineFrame, std::string> DeflickerWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInputBitmapOrErr = GetInputPreviewFrame(true, fullSize, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    return pInputBitmapOrErr.value();
}

REGISTER_TOOLS_ITEM( DeflickerWindow )

ACMB_GUI_NAMESPACE_END
