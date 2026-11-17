#include "ImageReaderWindow.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"
#include "./../Codecs/imagedecoder.h"
#include "imgui/imgui_internal.h"

#include <sstream>
#include "DarkFrameWindow.h"

ACMB_GUI_NAMESPACE_BEGIN



ImageReaderWindow::ImageReaderWindow(  )
    : PipelineElementWindow( "Import Images" )
    , FileListUser(this)
{
}

void ImageReaderWindow::DrawPipelineElementControls()
{
    FileListUser::DrawControls();
}

void ImageReaderWindow::ResetTasks(){
    PipelineElementWindow::ResetTasks();
}

Expected<PipelineFrame, std::string> ImageReaderWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    Size size;
    if ( fullSize )
    {
        auto params = LoadFrameParams(_currentFrameIdx);
        if (!params)
            return unexpected(params.error());
        size = Size{int(params->GetWidth()), int(params->GetHeight())};
    }
    else
    {
        const RectF rect = MainWindow::GetInstance().GetImageRegionAvail();
        size = Size{ int( rect.width ), int( rect.height ) };
    }

    auto resOrErr = ReadFramePreview( _currentFrameIdx, size );
    if ( resOrErr )
    {
        return PipelineFrame{*resOrErr, nullptr};
    }

    if ( isCanceled && isCanceled() )
        return unexpected("Preview generation was canceled");

    return unexpected( resOrErr.error() );
}

Expected<PipelineFrame, std::string> ImageReaderWindow::RunTask(size_t i, const TaskContext&)
{
    try
    {
        auto frame = ReadFrame(int(i));
        if (!frame) return unexpected(frame.error());
        return PipelineFrame{*frame, nullptr};
    }
    catch ( std::exception& e )
    {
        return unexpected( e.what() );
    }
}

Expected<Size, std::string> ImageReaderWindow::GetBitmapSize()
{
    return GetFrameSize( _currentFrameIdx );
}

void ImageReaderWindow::OnSelectedFrameChanged(int idx)
{
    OnPreviewedFrameNumberChanged(idx);
}

void ImageReaderWindow::OnFileListChanged()
{
    OnFileListChanged(GetTotalFrameCount() - 1);
}

void ImageReaderWindow::OnFileListChanged(int selectedFrame)
{    
    _taskCount = GetTotalFrameCount();
    ImGui::CloseCurrentPopup();
    ResetProgress(PropagationDir::Forward);

    FileListUser::OnFileListChanged(selectedFrame);

    PipelineElementWindow* pElement = this;
    while ( pElement && pElement->GetOutput() )
    {
        pElement = pElement->GetOutput().get();
    }

    pElement->GetTaskCount(true);
}

std::string ImageReaderWindow::GetWindowName() const
{
    return _name;
}

std::string ImageReaderWindow::GetFileFilters() const
{
    return ImageDecoder::GetFilters();
}

void ImageReaderWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    FileListUser::Serialize( out );
    SerializeFileOrder(out);
}

bool ImageReaderWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;

    if ( !FileListUser::Deserialize( in, _remainingBytes ) ) return false;
    DeserializeFileOrder(in, _remainingBytes);

    /*for ( size_t i = 0; i < _fileNames.size(); ++i )
    {
        auto& fileName = _fileNames[i];
        try
        {
            auto pDecoder = ImageDecoder::Create( fileName );
            _taskCount += pDecoder->GetFrameCount();
            _taskNumberToFileIndex[int( _taskCount - 1 )] = int( i );
        }
        catch ( std::exception& e )
        {
            _error = e.what();
            _showError = true;
            return false;
        }        
    }*/
    return true;
}

int ImageReaderWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize()
        + FileListUser::GetSerializedStringSize() + sizeof(uint8_t);
}

std::string ImageReaderWindow::GetTaskName( size_t taskNumber ) const
{
    auto resOrErr = GetFrameSourceName(int(taskNumber));
    if ( resOrErr )
        return *resOrErr;
    else
        return resOrErr.error();
}

size_t ImageReaderWindow::GetTaskCount( bool )
{
    if ( _taskCount == 0 )
    {
        _taskCount = GetTotalFrameCount();
    }

    return _taskCount;
}

REGISTER_TOOLS_ITEM( ImageReaderWindow )

ACMB_GUI_NAMESPACE_END
