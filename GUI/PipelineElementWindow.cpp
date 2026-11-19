#include "PipelineElementWindow.h"
#include "Serializer.h"
#include "MainWindow.h"
#include "ImGuiHelpers.h"
#include "SettingsInterpolationUser.h"
#include "ScrollablePanels.h"
#include "StepPresentation.h"
#include "FileDialog.h"

#include "./../Registrator/stacker.h"
#include "./../Cuda/CudaInfo.h"
#include "./../Cuda/CudaStacker.h"
#include "./../Transforms/ResizeTransform.h"
#include "./../Transforms/converter.h"

#include "imgui/imgui_internal.h"



static int uniqueId = 0;
ACMB_GUI_NAMESPACE_BEGIN

namespace
{
    PreviewFrameCache<PipelineFrame> previewFrameCache{size_t(512) * 1024 * 1024};
}

Expected<PipelineFrame, std::string> PipelineElementWindow::GetCachedPreviewFrame(
    bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    const auto generation = _cacheGeneration.load();
    const auto region = fullSize ? RectF{} : MainWindow::GetInstance().GetImageRegionAvail();
    const PreviewCacheKey key{GetPreviewedFrameNumber(), int(region.width), int(region.height),
        forNextElement, fullSize};
    return GetOrCreatePreviewFrame(generation, key, isCanceled, [&] {
        return GeneratePreviewFrame(forNextElement, fullSize, isCanceled);
    });
}

Expected<PipelineFrame, std::string> PipelineElementWindow::GetNativePreviewFrame(
    int taskNumber, std::function<bool()> isCanceled)
{
    if (taskNumber < 0)
        return unexpected("No frame selected");
    const TaskContext context{false, std::move(isCanceled)};
    return GetOrCreatePreviewFrame(_cacheGeneration.load(), {taskNumber, 0, 0, true, true, true},
        context.isCanceled, [&] {
        return context.Evaluate(*this, size_t(taskNumber));
    });
}

Expected<PipelineFrame, std::string> PipelineElementWindow::GetOrCreatePreviewFrame(
    const std::shared_ptr<PreviewCacheGeneration>& generation, PreviewCacheKey key,
    const std::function<bool()>& isCanceled, const std::function<Expected<PipelineFrame, std::string>()>& generate)
{
    if ((isCanceled && isCanceled()) || !generation->valid.load())


        return unexpected("Preview generation cancelled");
    if (auto cached = previewFrameCache.Find(generation, key))
        return cached->CloneImage();
    auto result = generate();
    if (!result) return unexpected(result.error());
    if ((isCanceled && isCanceled()) || !generation->valid.load())
        return unexpected("Preview generation cancelled");
    result->Validate();
    const size_t bytes = (result->bitmap ? size_t(result->bitmap->GetByteSize()) : 0) +
        (result->skyMask ? size_t(result->skyMask->GetByteSize()) : 0);
    previewFrameCache.Store(generation, key, std::make_shared<const PipelineFrame>(*result), bytes);
    // Tools may modify inputs in place. Never expose cached image pixels.
    return result->CloneImage();
}

PipelineElementWindow::PipelineElementWindow(const std::string& name)
    : Window( name + "##C" + std::to_string(uniqueId++), { cElementWidth, cElementHeight } )
{
}

Expected<IBitmapPtr, std::string> PipelineElementWindow::RunTaskAndReportProgress(size_t i)
{
    auto result = RunFrameAndReportProgress(i);
    if (!result) return unexpected(result.error());
    return result->bitmap;
}

Expected<IBitmapPtr, std::string> PipelineElementWindow::GeneratePreviewBitmap(bool forNextElement,
    bool fullSize, std::function<bool()> isCanceled)
{
    auto result = GetCachedPreviewFrame(forNextElement, fullSize, isCanceled);
    if (!result) return unexpected(result.error());
    return forNextElement ? result->bitmap : GetPreviewDisplayBitmap(*result);
}

PipelineFrame PipelineElementWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t taskNumber)
{
    source.Validate();
    return source.WithBitmap(ProcessBitmapFromPrimaryInput(source.bitmap, taskNumber));
}

Expected<PipelineFrame, std::string> PipelineElementWindow::RunFrameAndReportProgress( size_t i )
{
    const TaskContext context{true, [] { return MainWindow::GetInstance().IsProcessingCancelled(); }};
    return context.Evaluate(*this, i);
}

Expected<PipelineFrame, std::string> PipelineElementWindow::TaskContext::Evaluate(
    PipelineElementWindow& element, size_t i) const
{
    Expected<PipelineFrame, std::string> res;
    try
    {
        if (!reportProgress && isCanceled && isCanceled())
            return unexpected("Preview generation cancelled");
        res = element.RunTask(i, *this);
        if (res) res->Validate();
        if (isCanceled && isCanceled())
            throw std::runtime_error(reportProgress ? "Processing was interrupted" : "Preview generation cancelled");
    }
    catch ( std::exception& e )
    {
        if (reportProgress)
            element.ResetProgress(PropagationDir::Both);
        return unexpected( e.what() );
    }

    if (reportProgress)
        element._completedTaskCount = res.has_value() ? i + 1 : 0;
    return res;
}

Expected<PipelineFrame, std::string> PipelineElementWindow::RunTask(size_t i, const TaskContext& context)
{
    const auto pPrimaryInput = GetInput();
    if ( !pPrimaryInput )
        return unexpected( "Primary input of the '" + _name + "' element is not set" );

    const size_t primaryInputTaskCount = pPrimaryInput->GetTaskCount();
    if ( primaryInputTaskCount == 0 )
        return unexpected( "No input frames for the'" + _name + "' element" );

    const auto taskRes = context.Evaluate(*pPrimaryInput, i);
    if ( !taskRes.has_value() )
        return unexpected( taskRes.error() );

    try
    {
        auto res = ProcessFrameFromPrimaryInput( taskRes.value(), i );
        if (context.reportProgress && !_error.empty())
            return unexpected( _error );

        return res;
    }
    catch ( std::exception& e )
    {
        return unexpected( e.what() );
    }

}

Expected<PipelineFrame, std::string> PipelineElementWindow::GetInputPreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled) const
{
    auto pInput = GetInput();
    if ( !pInput )
        return unexpected("Primary input of the '" + _name + "' element is not set");

    auto pInputBitmapOrErr = pInput->GetCachedPreviewFrame(forNextElement, fullSize, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    return *pInputBitmapOrErr;
}

std::shared_ptr<PipelineElementWindow>  PipelineElementWindow::GetInput() const
{
    return _input.lock();
}

void PipelineElementWindow::SetInput( std::shared_ptr<PipelineElementWindow> pLeftInput )
{
    ResetPreview(PropagationDir::Forward);
    _input = pLeftInput;
    OnInputChanged();
}

std::shared_ptr<PipelineElementWindow>  PipelineElementWindow::GetOutput() const
{
    return _output;
}

void PipelineElementWindow::SetOutput( std::shared_ptr<PipelineElementWindow> pElement )
{
    _output = pElement;
}

int PipelineElementWindow::GetFollowingElementsCount() const
{
    int count = 1;
    auto pOutput = this;
    while ( pOutput = pOutput->GetOutput().get() )
    {
        ++count;
    }
    return count;
}

size_t PipelineElementWindow::GetTaskCount(bool update)
{
    if ( update || _taskCount == 0 )
    {
        auto pPrimaryInput = GetInput();
        if ( pPrimaryInput )
        {
            _taskCount = pPrimaryInput->GetTaskCount(update);
            if ( auto pSettingsInterpolationUser = dynamic_cast<ISettingsInterpolationUser*>(this); update && pSettingsInterpolationUser != nullptr)
            {
                pSettingsInterpolationUser->CutExtraKeyframes( std::max ( int( _taskCount ), 1 ) );
            }
        }
    }

    return _taskCount;
}

size_t PipelineElementWindow::GetCompletedTaskCount()
{
    return _completedTaskCount;
}

void PipelineElementWindow::ResetTasks()
{
    _completedTaskCount = 0;
    _taskReadiness = 0;
}

void PipelineElementWindow::ResetProgress( PropagationDir dir )
{
    ResetTasks();

    if ( int( dir ) & int( PropagationDir::Backward ) )
    {
        auto pPrimaryInput = GetInput();
        if ( pPrimaryInput && pPrimaryInput->GetCompletedTaskCount() > 0 )
            pPrimaryInput->ResetProgress( dir );
    }
    
    if ( int( dir ) & int( PropagationDir::Forward ) )
    {        
        if ( auto pOutput = GetOutput() )
        {
            //if ( pOutput->GetInput().get() == this && std::dynamic_pointer_cast< StackerWindow >(pOutput) == nullptr )
                //pOutput->_taskCount = _taskCount;

            pOutput->ResetProgress( dir );
        }
    }
}

bool PipelineElementWindow::DrawHeader()
{
    if ( !Window::DrawHeader() )
        return false;

    auto window = ImGui::GetCurrentWindow();
    constexpr float titleBarHeight = 24.0f;

    const auto oldCursorPos = ImGui::GetCursorPos();
    const ImVec2 topLeft{ window->Pos.x + 1, window->Pos.y + 1 };
    const ImVec2 bottomRight{ topLeft.x + _size.x - 2, topLeft.y + titleBarHeight - 2 };
    
    auto drawList = ImGui::GetWindowDrawList();
    ImGui::PushClipRect( topLeft, bottomRight, false );
    drawList->AddRectFilled( topLeft, bottomRight, ImGui::GetColorU32( ImGuiCol_TitleBgActive ) );
    
    ImGui::SetCursorPosY( oldCursorPos.y - ImGui::GetStyle().WindowPadding.y * 0.5f );
    ImGui::Text( "%s", _name.substr(0, _name.find_first_of('#') ).c_str());
    
    ImGui::PopClipRect();
    ImGui::SetCursorPosY( oldCursorPos.y + titleBarHeight );
    return true;
}

int PipelineElementWindow::GetElementsCount() const
{
    int count = 1;
    auto pOutput = this;
    while ( pOutput = pOutput->GetOutput().get() )
    {
        ++count;
    }
    return count;
}

void PipelineElementWindow::DrawDialog()
{
    DrawSettings();
}

float PipelineElementWindow::GetProgress()
{
    const auto tasks = GetTaskCount();
    return tasks > 0 ? (float(_completedTaskCount) + _taskReadiness) / float(tasks) : 0;
}

void PipelineElementWindow::DrawCompactCard(ImVec2 size)
{
    const auto tasks = GetTaskCount();
    const char* status = _showError ? "Error" :
        tasks > 0 && _completedTaskCount >= tasks ? "Complete" :
        _completedTaskCount > 0 || _taskReadiness > 0 ? "Processing" : "Ready";
    RenderCompactStepCard(this, _name.c_str(), size, status);
}

void PipelineElementWindow::DrawSettings(const std::function<void()>& extraControls)
{
    RenderStepSettings(this, _name.c_str(), MainWindow::GetInstance().IsInterfaceLocked(),
        [&](float width) {
            _itemWidth = width;
            UI::SettingsParentScope parent(this);
            DrawPipelineElementControls();
            if (extraControls)
                extraControls();
        });
}

void PipelineElementWindow::DrawAuxiliaryUi()
{
    ImGui::PushID(this);
    DrawElementAuxiliaryUi();
    if (_showError && !FileDialog::Instance().IsOpened() &&
        (!ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) ||
        ImGui::IsPopupOpen(" Error##modal")))
        UI::ShowModalMessage({_error}, UI::ModalMessageType::Error, _showError);
    ImGui::PopID();
}

void PipelineElementWindow::Serialize( std::ostream& out ) const
{
    gui::Serialize( GetSerializedStringSize(), out );
    gui::Serialize( _name, out );
}

bool PipelineElementWindow::Deserialize( std::istream& in )
{
    _remainingBytes = sizeof( int );
    _remainingBytes = gui::Deserialize<int>( in, _remainingBytes );

    auto savedName = gui::Deserialize<std::string>( in, _remainingBytes );
    if ( savedName.empty() || savedName.back() == '\0' )
        return false;
    
    _name = std::move( savedName );
    return true;
}

int PipelineElementWindow::GetSerializedStringSize() const
{
    return gui::GetSerializedStringSize(_name);
}

std::string PipelineElementWindow::GetTaskName(size_t taskNumber) const
{
    auto pPrimaryInput = GetInput();
    return pPrimaryInput ? pPrimaryInput->GetTaskName(taskNumber) : std::string{};
}

std::string PipelineElementWindow::GeneratePreviewBitmapAsync(bool forNextElement, bool fullSize)
{
    if ( !GetPreviewData() )
    {
        _previewWorkers.emplace_back();
        auto self = std::static_pointer_cast<PipelineElementWindow>(shared_from_this());
        auto publication = _previewState;
        // Read UI geometry on the UI thread, before starting the worker.
        const auto region = MainWindow::GetInstance().GetImageRegionAvail();
        const Size previewSize{int(region.width), int(region.height)};
        _previewWorkers.back().Start( [self, publication, previewSize, forNextElement, fullSize]( std::function<bool(std::optional<float>)> reportProgress )
        {
            auto isCanceled = [reportProgress]() -> bool
            {
                return !reportProgress(std::nullopt);
            };

            auto pPreviewOrErr = self->GetCachedPreviewFrame(forNextElement, fullSize, isCanceled);
            if ( !pPreviewOrErr.has_value())
            {
                throw std::runtime_error(pPreviewOrErr.error());
            }
            if ( !reportProgress(0.5f) )
                return std::string( "Preview generation cancelled") ;

            auto targetSizeOrErr = fullSize ? self->GetBitmapSize() : previewSize;
            if ( !targetSizeOrErr )
            {
                throw std::runtime_error(targetSizeOrErr.error());
            }

            if ( !reportProgress(0.52f) )
                return std::string("Preview generation cancelled");

            const auto targetSize = targetSizeOrErr.value();
            auto pPreview = forNextElement ? pPreviewOrErr->bitmap : self->GetPreviewDisplayBitmap(*pPreviewOrErr);
            if ( !pPreview)
                throw std::runtime_error("Preview bitmap is null");

            if ( !reportProgress(0.55f) )
                return std::string("Preview generation cancelled");

            Size srcSize{ int(pPreview->GetWidth()),int(pPreview->GetHeight()) };
            IBitmapPtr pResizedPreview;
            if ( targetSize != srcSize )
            {
                pResizedPreview = ResizeTransform::Resize(pPreview, ResizeTransform::GetSizeWithPreservedRatio(srcSize, targetSize));
            }
            else
            {
                pResizedPreview = pPreview;
            }
            
            if ( !reportProgress(0.8f) )
                return std::string("Preview generation cancelled");

            auto result = std::make_shared<PreviewData>();
            result->cameraSettings = pPreviewOrErr->bitmap->GetCameraSettings();
            result->grayscale = GetColorSpace(pResizedPreview->GetPixelFormat()) == ColorSpace::Gray;
            result->displayBitmap = Converter::Convert(pResizedPreview, PixelFormat::RGBA32);
            if (!reportProgress(0.9f))
                return std::string("Preview generation cancelled");
            const auto& display = result->displayBitmap;
            result->histogram = BuildPreviewHistogram(display->GetWidth(), display->GetHeight(),
                [&](uint32_t y) { return reinterpret_cast<const uint8_t*>(display->GetPlanarScanline(y)); }, 4);
            if (!reportProgress(1.0f))
                return std::string("Preview generation cancelled");
            publication->data.store(std::move(result), std::memory_order_release);
            return std::string{};
        });

        return "";
    }

    return "";
}

Expected<std::shared_ptr<Texture>, std::string> PipelineElementWindow::GetPreviewTexture()
{
    if ( auto preview = GetPreviewData(); !preview )
    {
        for ( auto it = _previewWorkers.begin(); it != _previewWorkers.end(); )
        {
            const auto status = it->GetStatus();
            if (status == AsyncWorker::Status::Failed && !it->IsCancellationRequested())
            {
                auto error = it->GetErrorMessage();
                return unexpected(error.empty() ? std::string("Preview generation failed") : std::move(error));
            }
            if ( status != AsyncWorker::Status::Idle && status != AsyncWorker::Status::Running )
            {
                it = _previewWorkers.erase(it);
            }
            else
            {
                ++it;
            }
        }

        if ( _previewWorkers.empty() )
        {
            auto resOrErr = GeneratePreviewBitmapAsync(false, false);
            if ( !resOrErr.empty() )
            {
                return unexpected(resOrErr);
            }
        }       
    }
    else if ( _uploadedPreview != preview )
    {
        _pPreviewTexture = std::make_shared<Texture>(preview->displayBitmap);
        _uploadedPreview = preview;
    }

    return _pPreviewTexture;
}

void PipelineElementWindow::ResetPreview( PropagationDir dir )
{
    for (auto& worker : _previewWorkers)
        worker.Cancel();
    _previewState = std::make_shared<PreviewState>();
    previewFrameCache.Invalidate(_cacheGeneration.exchange(std::make_shared<PreviewCacheGeneration>()));

    if ( int(dir) & int(PropagationDir::Forward) )
    {
        if ( auto output = GetOutput() )
            output->ResetPreview(PropagationDir::Forward);
    }

    if ( int(dir) & int(PropagationDir::Backward) )
    {
        if ( auto input = GetInput() )
            input->ResetPreview(PropagationDir::Backward);
    }
}

Expected<Size, std::string> PipelineElementWindow::GetBitmapSize()
{
    auto pPrimaryInput = GetInput();
    if ( !pPrimaryInput )
        return unexpected( "no primary input element" );

    return pPrimaryInput->GetBitmapSize();
}

Expected<ImageParams, std::string> PipelineElementWindow::GetImageParams()
{
    auto input = GetInput();
    if (!input)
        return unexpected("no primary input element");
    auto params = input->GetImageParams();
    if (!params)
        return unexpected(params.error());
    auto size = GetBitmapSize();
    if (!size)
        return unexpected(size.error());
    return ImageParams(size->width, size->height, GetOutputPixelFormat(params->GetPixelFormat()));
}

void PipelineElementWindow::OnPreviewedFrameNumberChanged(int val)
{
    if ( GetPreviewedFrameNumber() == val || val < 0 || val >= _taskCount )
        return;

    SetPreviewedFrameNumber(val);
    ResetPreview(PropagationDir::None);

    auto pInput = GetInput();
    while ( pInput )
    {
        pInput->OnPreviewedFrameNumberChanged(val);
        pInput->ResetPreview(PropagationDir::None);

        pInput = pInput->GetInput();
    }

    auto pOutput = GetOutput();
    while ( pOutput)
    {
        pOutput->ResetPreview(PropagationDir::None);
        pOutput->OnPreviewedFrameNumberChanged(val);

        pOutput = pOutput->GetOutput();
    }
}

ACMB_GUI_NAMESPACE_END
