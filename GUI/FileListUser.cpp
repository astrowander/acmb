#include "FileListUser.h"
#include "FileDialog.h"
#include "Serializer.h"

#include "./../Codecs/imagedecoder.h"
#include "./../Registrator/stacker.h"

#include <algorithm>

ACMB_GUI_NAMESPACE_BEGIN

int FileListUser::GetFileEndFrame(size_t fileIndex) const
{
    return fileIndex + 1 < _frameIndicesStartsWith.size()
        ? _frameIndicesStartsWith[fileIndex + 1] : _totalFrameCount;
}

int FileListUser::GetOrderedFileStartFrame(size_t fileIndex, bool reverse) const
{
    return reverse ? _totalFrameCount - GetFileEndFrame(fileIndex)
        : _frameIndicesStartsWith[fileIndex];
}

size_t FileListUser::GetFileIndex(int frameIdx, bool reverse) const
{
    // Mirror the lookup to find the file, then use its ordered start to find the local frame.
    const int lookupFrame = reverse ? _totalFrameCount - 1 - frameIdx : frameIdx;
    const auto next = std::upper_bound(_frameIndicesStartsWith.begin(), _frameIndicesStartsWith.end(), lookupFrame);
    return size_t(std::distance(_frameIndicesStartsWith.begin(), next) - 1);
}

void FileListUser::PrepareFrameForReading(int frameIdx) const
{
    if ( frameIdx < 0 || frameIdx >= _totalFrameCount )
    {
        _lastDecodedFileIdx = -1;
        _pDecoder.reset();
        return;
    }

    const int fileIdx = int(GetFileIndex(frameIdx, _reverseFileOrder));

    if ( _pDecoder && _lastDecodedFileIdx == fileIdx )
        return;

    _pDecoder = ImageDecoder::Create( _fileNames[fileIdx] );
    _lastDecodedFileIdx = fileIdx;
    CacheDecoderParams(size_t(fileIdx));
}

void FileListUser::CacheDecoderParams(size_t fileIndex) const
{
    auto previous = _frameParams.load(std::memory_order_acquire);
    auto cache = previous ? std::make_shared<FrameParamsCache>(*previous) : std::make_shared<FrameParamsCache>();
    cache->resize(_fileNames.size());
    (*cache)[fileIndex] = ImageParams(_pDecoder->GetWidth(), _pDecoder->GetHeight(), _pDecoder->GetPixelFormat());
    _frameParams.store(std::move(cache), std::memory_order_release);
}

Expected<void, std::string> FileListUser::AddFile(const std::string& fileName)
{
    std::lock_guard<std::mutex> lock(_mutex);
    try
    {
        auto decoder = ImageDecoder::Create(fileName);
        _fileNames.push_back(fileName);

        const int indicesStartsWith = _totalFrameCount;

        _frameIndicesStartsWith.push_back(indicesStartsWith);
        _pDecoder = std::move(decoder);
        _lastDecodedFileIdx = int(_fileNames.size()) - 1;
        _totalFrameCount += _pDecoder->GetFrameCount();
        _pStackedFrames.reset();
        CacheDecoderParams(size_t(_lastDecodedFileIdx));

        return {};
    }
    catch ( std::exception& e )
    {
        return unexpected(e.what());
    }
}

Expected<Size, std::string> FileListUser::GetFrameSize(int idx) const
{
    auto params = GetFrameParams(idx);
    if (!params)
        return unexpected(params.error());
    return Size{int(params->GetWidth()), int(params->GetHeight())};
}

Expected<ImageParams, std::string> FileListUser::GetFrameParams(int idx) const
{
    if (idx < 0 || idx >= _totalFrameCount)
        return unexpected("No frame selected");
    // Rendering never acquires the decoder mutex or opens a file. Missing entries
    // after project load are populated by the first background preview read.
    auto cache = _frameParams.load(std::memory_order_acquire);
    const auto index = GetFileIndex(idx, _reverseFileOrder);
    if (!cache || index >= cache->size() || !(*cache)[index])
        return unexpected("Frame metadata not loaded yet");
    return *(*cache)[index];
}

Expected<IBitmapPtr, std::string> FileListUser::ReadFrameUnlocked(int idx) const
{
    PrepareFrameForReading(idx);
    if ( !_pDecoder )
        return unexpected( "FileListUser::ReadFrame: No decoder" );

    return _pDecoder->ReadBitmap( idx - GetOrderedFileStartFrame(_lastDecodedFileIdx, _reverseFileOrder) );
}

Expected<ImageParams, std::string> FileListUser::LoadFrameParams(int idx) const
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (idx < 0 || idx >= _totalFrameCount)
        return unexpected("No frame selected");
    try
    {
        PrepareFrameForReading(idx);
        return GetFrameParams(idx);
    }
    catch (const std::exception& error)
    {
        return unexpected(error.what());
    }
}

Expected<IBitmapPtr, std::string>  FileListUser::ReadFrame(int idx) const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return ReadFrameUnlocked(idx);
}

Expected<IBitmapPtr, std::string> FileListUser::ReadFramePreview(int idx, Size size) const
{
    std::lock_guard<std::mutex> lock(_mutex);

    PrepareFrameForReading(idx);
    if ( !_pDecoder )
        return unexpected("FileListUser::ReadFrame: No decoder");

    return _pDecoder->ReadPreview(size);
}

Expected<std::string, std::string> FileListUser::GetFrameSourceName(int idx) const
{
    std::lock_guard<std::mutex> lock(_mutex);

    PrepareFrameForReading(idx);
    if ( !_pDecoder )
        return unexpected( "FileListUser::GetFrameSourceName: No decoder" );

    return _fileNames[_lastDecodedFileIdx];
}

int FileListUser::GetTotalFrameCount() const
{
    return _totalFrameCount;
}

void FileListUser::DrawControls()
{
    const float itemWidth = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const bool wasReversed = _reverseFileOrder;
    bool reverse = wasReversed;
    if ( UI::Checkbox("Reverse file order", &reverse, "Process files from last to first", _pHost) )
    {
        int selectedFrame = -1;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            if ( _currentFrameIdx >= 0 && _currentFrameIdx < _totalFrameCount )
            {
                const auto index = GetFileIndex(_currentFrameIdx, wasReversed);
                const int localFrame = _currentFrameIdx - GetOrderedFileStartFrame(index, wasReversed);
                selectedFrame = GetOrderedFileStartFrame(index, reverse) + localFrame;
            }
            _reverseFileOrder = reverse;
            _pStackedFrames.reset();
        }
        OnFileListChanged(selectedFrame);
    }

    if ( ImGui::BeginListBox("##ImageList", { itemWidth, 110 }) )
    {
        for ( size_t row = 0; row < _fileNames.size(); ++row )
        {
            const size_t i = reverse ? _fileNames.size() - 1 - row : row;
            const int firstFrame = GetOrderedFileStartFrame(i, reverse);
            const int frameCount = GetFileEndFrame(i) - _frameIndicesStartsWith[i];
            const bool is_selected = _currentFrameIdx >= firstFrame && _currentFrameIdx < firstFrame + frameCount;
            const std::string shortName = _fileNames[i].substr(_fileNames[i].find_last_of("\\/") + 1);
            if ( ImGui::Selectable(shortName.c_str(), is_selected) )
            {
                OnSelectedFrameChanged(firstFrame);
                _currentFrameIdx = firstFrame;
            }
            // Set the initial focus when opening the combo (scrolling + keyboard navigation focus)
            if ( is_selected )
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndListBox();
    }

    ImGui::Text("%d frames in %d files", _totalFrameCount, int(_fileNames.size()));

    auto fileDialog = FileDialog::Instance();
    const auto openDialogName = _pHost->GetUiKey("SelectImagesDialog");

    UI::Button("Select Images", { itemWidth, 0 }, [&]
    {

        static auto filters = GetFileFilters();
        fileDialog.OpenDialog(openDialogName, "Select Images", filters.c_str(), _workingDirectory.c_str(), 0);
    }, "Add images to the importing list", _pHost);

    ImGui::BeginDisabled(_currentFrameIdx < 0 || _currentFrameIdx >= _totalFrameCount);
    UI::Button("Delete Item", { itemWidth, 0 }, [&]
    {
        int nextFrame = -1;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            const auto index = GetFileIndex(_currentFrameIdx, reverse);
            const int firstFrame = GetOrderedFileStartFrame(index, reverse);
            const int removedFrames = GetFileEndFrame(index) - _frameIndicesStartsWith[index];
            _fileNames.erase(_fileNames.begin() + index);
            if (auto previous = _frameParams.load(std::memory_order_acquire))
            {
                auto cache = std::make_shared<FrameParamsCache>(*previous);
                if (index < cache->size()) cache->erase(cache->begin() + index);
                _frameParams.store(std::move(cache), std::memory_order_release);
            }
            _frameIndicesStartsWith.erase(_frameIndicesStartsWith.begin() + index);
            for (size_t i = index; i < _frameIndicesStartsWith.size(); ++i)
                _frameIndicesStartsWith[i] -= removedFrames;
            _totalFrameCount -= removedFrames;
            _pStackedFrames.reset();
            _pDecoder.reset();
            _lastDecodedFileIdx = -1;
            _currentFrameIdx = -1;
            nextFrame = _totalFrameCount > 0 ? std::min(firstFrame, _totalFrameCount - 1) : -1;
        }
        OnFileListChanged(nextFrame);
    }, "Remove the selected file from the list", _pHost);
    ImGui::EndDisabled();

    UI::Button("Clear List", { itemWidth, 0 }, [&]
    {
        CleanUp();
        OnFileListChanged(-1);
    }, "Delete all images from the importing list", _pHost);

}

void FileListUser::DrawDialogs()
{
    auto fileDialog = FileDialog::Instance();
    const auto openDialogName = _pHost->GetUiKey("SelectImagesDialog");
    if ( fileDialog.Display(openDialogName, {}, { 300 * PipelineElementWindow::cMenuScaling, 200 * PipelineElementWindow::cMenuScaling }) )
    {
        _workingDirectory = fileDialog.GetCurrentPath() + "/";
        sLastUsedDirectory = _workingDirectory;
        // action if OK
        if ( fileDialog.IsOk() )
        {
            const auto selection = fileDialog.GetSelection();
            for ( const auto& it : selection )
            {
                const auto path = _workingDirectory + it.first;
                AddFile(path);
            }
        }
        OnFileListChanged(GetTotalFrameCount() - 1);
        // close
        fileDialog.Close();
    }
}

void FileListUser::Serialize(std::ostream& out) const
{
    gui::Serialize(_fileNames, out);
    gui::Serialize(_frameIndicesStartsWith, out);
    gui::Serialize(_totalFrameCount, out);
    gui::Serialize(_currentFrameIdx, out);
    gui::Serialize(_workingDirectory, out);
}

bool FileListUser::Deserialize(std::istream& in, int& remainingBytes)
{
    std::lock_guard lock(_mutex);
    _pStackedFrames.reset();
    _reverseFileOrder = false;
    _frameParams.store(nullptr, std::memory_order_release);
    _pDecoder.reset();
    _lastDecodedFileIdx = -1;
    _fileNames = gui::Deserialize<std::vector<std::string>>( in, remainingBytes );
    _frameIndicesStartsWith = gui::Deserialize<std::vector<int>>( in, remainingBytes );
    _totalFrameCount = gui::Deserialize<int>( in, remainingBytes );
    _currentFrameIdx = gui::Deserialize<int>( in, remainingBytes );
    _workingDirectory = gui::Deserialize<std::string>( in, remainingBytes );
    return true;
}

int FileListUser::GetSerializedStringSize() const
{
    return gui::GetSerializedStringSize( _fileNames )
        + gui::GetSerializedStringSize( _frameIndicesStartsWith )
        + gui::GetSerializedStringSize( _totalFrameCount )
        + gui::GetSerializedStringSize( _currentFrameIdx )
        + gui::GetSerializedStringSize( _workingDirectory );
}

void FileListUser::SerializeFileOrder(std::ostream& out) const
{
    gui::Serialize(uint8_t(_reverseFileOrder.load()), out);
}

void FileListUser::DeserializeFileOrder(std::istream& in, int& remainingBytes)
{
    if ( remainingBytes > 0 )
        _reverseFileOrder = gui::Deserialize<uint8_t>(in, remainingBytes) != 0;
}

IBitmapPtr FileListUser::GetBitmapOfStackedFrames()
{
    std::lock_guard<std::mutex> lock(_mutex);
    if ( _pStackedFrames )
        return _pStackedFrames;

    if ( _totalFrameCount == 0 )
        return nullptr;
    
    auto readFrame = [this](int i) {
        auto frame = ReadFrameUnlocked(i);
        if (!frame)
            throw std::runtime_error(frame.error());
        return *frame;
    };
    auto pFrame = readFrame(0);

    Stacker stacker(*pFrame, acmb::StackMode::DarkOrFlat);
    stacker.AddBitmap(pFrame);

    for ( int i = 1; i < _totalFrameCount; ++i )
        stacker.AddBitmap(readFrame(i));

    _pStackedFrames = stacker.GetResult();
    return _pStackedFrames;
}

void FileListUser::OnFileListChanged(int selectedFrame)
{
    OnSelectedFrameChanged(selectedFrame);
    _currentFrameIdx = selectedFrame;
}

void FileListUser::CleanUp()
{
    std::lock_guard<std::mutex> lock(_mutex);

    _pStackedFrames = nullptr;
    _totalFrameCount = 0;
    _fileNames.clear();
    _frameIndicesStartsWith.clear();
    _currentFrameIdx = -1;
    _pDecoder = nullptr;
    _lastDecodedFileIdx = -1;
    _frameParams.store(nullptr, std::memory_order_release);
}


ACMB_GUI_NAMESPACE_END
