#pragma once
#include "ImGuiHelpers.h"
#include "PipelineElementWindow.h"

#include <mutex>
#include <optional>

ACMB_NAMESPACE_BEGIN
class ImageDecoder;
ACMB_NAMESPACE_END

ACMB_GUI_NAMESPACE_BEGIN

class FileListUser
{    
    PipelineElementWindow* _pHost = nullptr;

    mutable std::shared_ptr<ImageDecoder> _pDecoder;
    mutable std::mutex _mutex;
    using FrameParamsCache = std::vector<std::optional<ImageParams>>;
    mutable std::atomic<std::shared_ptr<const FrameParamsCache>> _frameParams;

    int _totalFrameCount = 0;

    inline static std::string sLastUsedDirectory = ".";
    std::string _workingDirectory = sLastUsedDirectory;
    std::vector<int> _frameIndicesStartsWith;
    std::vector<std::string> _fileNames;
    std::atomic<bool> _reverseFileOrder = false;
    IBitmapPtr _pStackedFrames;

protected:
    mutable int _currentFrameIdx = -1; // -1 means no current
    mutable int _lastDecodedFileIdx = -1;

private:
    int GetFileEndFrame(size_t fileIndex) const;
    int GetOrderedFileStartFrame(size_t fileIndex, bool reverse) const;
    size_t GetFileIndex(int frameIdx, bool reverse) const;
    void PrepareFrameForReading(int idx) const;
    void CacheDecoderParams(size_t fileIndex) const; // Caller holds _mutex.
    Expected<void, std::string> AddFile(const std::string& fileName);

    // Call only while holding _mutex (non-recursive). Used to avoid nested lock_guard.
    Expected<IBitmapPtr, std::string> ReadFrameUnlocked(int idx) const;

    virtual void OnSelectedFrameChanged(int idx) = 0;
    

    virtual std::string GetWindowName() const = 0;
    virtual std::string GetFileFilters() const = 0;
protected:
    FileListUser( PipelineElementWindow* pHost ) : _pHost(pHost) {}
    ~FileListUser() = default;

    Expected<Size, std::string> GetFrameSize(int idx) const;
    Expected<ImageParams, std::string> GetFrameParams(int idx) const; // Cache only; never waits for decoding.
    Expected<ImageParams, std::string> LoadFrameParams(int idx) const; // Preview/processing worker only.
    Expected<IBitmapPtr, std::string> ReadFrame(int idx) const;
    Expected<IBitmapPtr, std::string> ReadFramePreview(int idx, Size size) const;
    Expected<std::string, std::string> GetFrameSourceName(int idx) const;

    int GetTotalFrameCount() const;

    void DrawControls();
    void DrawDialogs();
    void Serialize(std::ostream& out) const;
    bool Deserialize(std::istream& in, int& remainingBytes);
    int GetSerializedStringSize() const;
    void SerializeFileOrder(std::ostream& out) const;
    void DeserializeFileOrder(std::istream& in, int& remainingBytes);

    IBitmapPtr GetBitmapOfStackedFrames();
    virtual void OnFileListChanged(int selectedFrame);

    void CleanUp();
};

ACMB_GUI_NAMESPACE_END
