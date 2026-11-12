#include "StackerWindow.h"
#include "CropPreviewInteraction.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "RegionalSettingsUi.h"
#include "PipelineFrameGeometry.h"
#include "../Transforms/ResizeTransform.h"
#include "ImGuiHelpers.h"
#include "./../Registrator/basestacker.h"
#include "./../Registrator/stacker.h"
#include "./../Cuda/CudaStacker.h"
#include "./../Transforms/ChannelEqualizer.h"

ACMB_GUI_NAMESPACE_BEGIN

namespace
{
// Star detection uses a recursive pixel walk. Keep the search area bounded.
constexpr int maxStarSizePixels = 50;

bool AlignsByStars(StackMode mode)
{
    return mode == StackMode::Light || mode == StackMode::Simple;
}
}

StackerWindow::StackerWindow(  )
    : PipelineElementWindow( "Stacker" )
{
    _taskCount = 1;
}

void StackerWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_settingsMutex);
    const bool hasMask=HasInputSkyGroundMask();
    if(hasMask && !_hasGroundSettings) {
        _groundSettings=GetGroundSettings();
        _hasGroundSettings=true;
    }
    DrawRegionalSettings(hasMask,_editingGround,[&](bool ground) {
        DrawSettingsControls(ground?_groundSettings:_skySettings,ground);
    });
}

RegionalStackSettings StackerWindow::GetGroundSettings() const
{
    if (_hasGroundSettings)
        return _groundSettings;
    auto settings = _skySettings;
    if (AlignsByStars(settings.mode))
        settings.mode = StackMode::LightNoAlign;
    return settings;
}

void StackerWindow::DrawSettingsControls(RegionalStackSettings& settings, bool ground)
{
    auto& mode = settings.mode;
    ImGui::Text( "Stack Mode" );
    UI::RadioButton( "Light Frames", ( int* ) (&mode), int( StackMode::Light ), "Input images will be debayered and aligned by stars before stacking" );
    UI::RadioButton( "Light (w/o alignment)", ( int* ) (&mode), int( StackMode::LightNoAlign ), "Input images will be stacked without alignment and then debayered" );
    UI::RadioButton( "Dark/Flat Frames", ( int* ) (&mode), int( StackMode::DarkOrFlat ), "Input images will be stacked as-is, without alignment and debayerization" );
    UI::RadioButton( "Star Trails", ( int* ) (&mode), int( StackMode::StarTrails ), "Generates image with star trails" );
    UI::RadioButton( "Simple", ( int* ) (&mode), int( StackMode::Simple ), "Input images will be debayered and roughly aligned by stars before stacking" );
    
    ImGui::Separator();    
    if (AlignsByStars(mode))
    {
        ImGui::Text( "Star Detection Threshold" );
        UI::DragFloat( "##StarDetectionThreshold", &settings.threshold, 0.1f, 0.0f, 100.0f,
                       "A group of pixels will be recognized as a star only if their luminosity is greater than this threshold (in percents) above the median value" );
        UI::DragInt("Min Star Size", &settings.minStarSize, 1, 1, settings.maxStarSize,
                    "Minimum width and height of a detected star in pixels");
        UI::DragInt("Max Star Size", &settings.maxStarSize, 1, settings.minStarSize, maxStarSizePixels,
                    "Maximum width and height of a detected star in pixels");
        DrawStarProbe(settings, ground);
    }
}

void StackerWindow::DrawStarProbe(const RegionalStackSettings& settings, bool ground)
{
    auto input = GetInput();
    UI::Checkbox("Star Count Area", &_useStarProbeArea, "Limit Count Stars to a rectangle on the input preview");
    if (_useStarProbeArea && input)
    {
        const auto size = input->GetBitmapSize();
        if (size && size->width > 0 && size->height > 0)
        {
            auto& area = _starProbeArea;
            area = ClampCropRect(area, *size);
            UI::DragInt("Left", &area.x, 1, 0, size->width - area.width, "Left edge of the star count area");
            UI::DragInt("Top", &area.y, 1, 0, size->height - area.height, "Top edge of the star count area");
            UI::DragInt("Width", &area.width, 1, 1, size->width - area.x, "Width of the star count area in pixels");
            UI::DragInt("Height", &area.height, 1, 1, size->height - area.y, "Height of the star count area in pixels");
        }
    }
    const bool locked = MainWindow::GetInstance().IsInterfaceLocked();
    ImGui::BeginDisabled(locked);
    const bool highlightChanged = ImGui::Checkbox("Highlight found stars", &_highlightFoundStars);
    ImGui::EndDisabled();
    if (highlightChanged && !IsStarProbeAreaVisible() && HasInputSkyGroundMask())
    {
        const bool preserveProbe = HasCurrentStarProbe();
        ResetPreview(PropagationDir::None);
        if (preserveProbe)
            _probeGeneration = _cacheGeneration.load();
    }

    ImGui::BeginDisabled(!input || _starProbe.IsRunning() || locked);
    const bool start = ImGui::Button("Count Stars");
    ImGui::EndDisabled();
    UI::SetTooltipIfHovered("Count stars on the current input preview at full resolution", MainWindow::cMenuScaling);

    if (start)
    {
        _probeGeneration = _cacheGeneration.load();
        _probeResult = std::make_shared<StarProbeResult>();
        _probeGround = ground;
        const auto area = _useStarProbeArea ? std::optional{_starProbeArea} : std::nullopt;
        _starProbe.Start([input, settings, ground, area, result = _probeResult](auto reportProgress) {
            const auto canceled = [&] { return !reportProgress(std::nullopt); };
            auto frame = input->GetCachedPreviewFrame(true, true, canceled);
            if (!frame)
                throw std::runtime_error(frame.error());
            if (!frame->bitmap)
                throw std::runtime_error("Input preview has no image");
            if (!canceled())
            {
                const Size size{int(frame->bitmap->GetWidth()), int(frame->bitmap->GetHeight())};
                const auto searchArea = area ? std::optional{ClampCropRect(*area, size)} : std::nullopt;
                result->imageSize = size;
                result->stars = FindStackerStars(*frame, settings, ground, searchArea);
            }
            return std::string{};
        });
    }

    if (!HasCurrentStarProbe() || _probeGround != ground)
        return;

    switch (_starProbe.GetStatus())
    {
        case AsyncWorker::Status::Running:
            ImGui::TextUnformatted("Counting stars...");
            break;
        case AsyncWorker::Status::Completed:
            ImGui::Text("Stars detected: %zu", _probeResult->stars.size());
            break;
        case AsyncWorker::Status::Failed:
            ImGui::TextWrapped("%s", _starProbe.GetErrorMessage().c_str());
            break;
        default:
            break;
    }
}

bool StackerWindow::HasCurrentStarProbe() const
{
    return _probeGeneration && _probeGeneration->valid.load();
}

bool StackerWindow::HasStarAlignment() const
{
    return AlignsByStars(_skySettings.mode) ||
        (HasInputSkyGroundMask() && AlignsByStars(GetGroundSettings().mode));
}

bool StackerWindow::IsStarProbeAreaVisible() const
{
    return _useStarProbeArea && HasStarAlignment();
}

void StackerWindow::DrawOnPreviewImage(ImDrawList* drawList, ImVec2 topLeft, ImVec2 previewSize)
{
    std::lock_guard lock(_settingsMutex);
    auto input = GetInput();
    if (!input)
        return;
    if (IsStarProbeAreaVisible())
    {
        const auto size = input->GetBitmapSize();
        if (size && size->width > 0 && size->height > 0)
            DrawCropRectOutline(drawList, ClampCropRect(_starProbeArea, *size), *size, topLeft, previewSize);
    }

    const auto preview = GetPreviewData();
    if (!_highlightFoundStars || !HasCurrentStarProbe() || _probeGround != _editingGround ||
        _starProbe.GetStatus() != AsyncWorker::Status::Completed || !preview || preview != GetDisplayedPreviewData())
        return;

    const auto& result = *_probeResult;
    const ImVec2 scale{previewSize.x / result.imageSize.width, previewSize.y / result.imageSize.height};
    drawList->PushClipRect(topLeft, {topLeft.x + previewSize.x, topLeft.y + previewSize.y}, true);
    for (const auto& star : result.stars)
    {
        const ImVec2 center{topLeft.x + float(star.center.x + 0.5) * scale.x,
                           topLeft.y + float(star.center.y + 0.5) * scale.y};
        const float radius = std::max(3.0f, 1.0f + 0.5f * std::max(star.rect.width * scale.x, star.rect.height * scale.y));
        drawList->AddCircle(center, radius, IM_COL32(255, 0, 0, 255), 0, 1.5f);
    }
    drawList->PopClipRect();
}

bool StackerWindow::DrawPreviewInteraction(ImVec2 topLeft, ImVec2 previewSize)
{
    std::lock_guard lock(_settingsMutex);
    auto input = GetInput();
    if (!input || !IsStarProbeAreaVisible() || previewSize.x <= 0 || previewSize.y <= 0)
        return false;
    const auto size = input->GetBitmapSize();
    if (!size || size->width <= 0 || size->height <= 0)
        return false;

    _starProbeArea = ClampCropRect(_starProbeArea, *size);
    return DrawCropBorderHandles(_starProbeArea, _starProbeDragStart, *size, topLeft, previewSize);
}

Expected<PipelineFrame, std::string> StackerWindow::RunTask( size_t i)
{
    std::lock_guard stackLock(_stackMutex);
    _completedTaskCount = 0;

    auto pInput = GetInput();
    if ( !pInput )
        return unexpected( "No primary input for the'" + _name + "' element" );

    const size_t inputTaskCount = pInput->GetTaskCount(i == 0);
    if ( inputTaskCount == 0 )
        return unexpected( "No input frames for the'" + _name + "' element" );

    try
    {
        auto pBitmap = pInput->RunFrameAndReportProgress( 0 );
        if ( !pBitmap )
            return unexpected( pBitmap.error() );

        RegionalStackSettings sky, ground;
        {
            std::lock_guard lock(_settingsMutex);
            sky = _skySettings;
            ground = GetGroundSettings();
        }
        if (pBitmap->skyMask) {
            auto result=StackRegionalFrames(inputTaskCount,[&](size_t frameIndex) {
                if(!frameIndex) return *pBitmap;
                auto frame=pInput->RunFrameAndReportProgress(frameIndex);
                if(!frame) throw std::runtime_error(frame.error());
                return *frame;
            },sky,ground,[] { return MainWindow::GetInstance().IsProcessingCancelled(); },
                [&](float progress){_taskReadiness=progress;});
            _completedTaskCount=1; _taskReadiness=0;
            return result;
        }
        std::shared_ptr<IStacker> pStacker;
        if ( sky.mode == StackMode::Simple )
        {
            pStacker = std::make_shared<SimpleStacker>( *pBitmap->bitmap );
        }
        else
        {
            pStacker = MainWindow::GetInstance( FontRegistry::Instance() ).isCudaEnabled() ? std::shared_ptr<BaseStacker>( new cuda::Stacker( *pBitmap->bitmap, sky.mode ) ) :
                std::shared_ptr<BaseStacker>( new Stacker( *pBitmap->bitmap, sky.mode ) );
        }
        pStacker->SetThreshold( sky.threshold );
        pStacker->SetMinStarSize( sky.minStarSize );
        pStacker->SetMaxStarSize( sky.maxStarSize );
        pStacker->AddBitmap(pBitmap->bitmap);
        _taskReadiness = 1.0f / (inputTaskCount + 1);

        for ( size_t i = 1; i < inputTaskCount; ++i )
        {
            pBitmap = pInput->RunFrameAndReportProgress( i );
            if ( !pBitmap )
                return unexpected( pBitmap.error() );

            if (pBitmap->skyMask)
                return unexpected("Stacking sky/ground masks is not supported yet. Place Select Sky/Ground after Stack.");
            pStacker->AddBitmap(pBitmap->bitmap);

            _taskReadiness = float( i ) / (inputTaskCount + 1);
        }

        auto res = pStacker->GetResult();
        _completedTaskCount = 1;
        _taskReadiness = 0.0f;
        return PipelineFrame{res, nullptr};
    }
    catch ( std::exception& e )
    {
        return unexpected( e.what() );
    }
}

void StackerWindow::Serialize( std::ostream& out ) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize( out );
    gui::Serialize(_skySettings.mode,out);
    gui::Serialize(_skySettings.threshold,out);
    gui::Serialize(_hasGroundSettings,out);
    gui::Serialize(_groundSettings.mode,out);
    gui::Serialize(_groundSettings.threshold,out);
    gui::Serialize(_skySettings.minStarSize,out);
    gui::Serialize(_skySettings.maxStarSize,out);
    gui::Serialize(_groundSettings.minStarSize,out);
    gui::Serialize(_groundSettings.maxStarSize,out);
    gui::Serialize(_useStarProbeArea,out);
    gui::Serialize(_starProbeArea,out);
    gui::Serialize(_highlightFoundStars,out);
}

bool StackerWindow::Deserialize( std::istream& in )
{
    std::lock_guard lock(_settingsMutex);
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _skySettings = {};
    _skySettings.mode = gui::Deserialize<StackMode>( in, _remainingBytes );
    _skySettings.threshold = gui::Deserialize<float>( in, _remainingBytes );
    _hasGroundSettings=false;
    _groundSettings=GetGroundSettings();
    if(_remainingBytes>0) {
        _hasGroundSettings=gui::Deserialize<bool>(in,_remainingBytes);
        _groundSettings.mode=gui::Deserialize<StackMode>(in,_remainingBytes);
        _groundSettings.threshold=gui::Deserialize<float>(in,_remainingBytes);
    }
    if (_remainingBytes >= int(4 * sizeof(int))) {
        for (auto* settings : {&_skySettings, &_groundSettings}) {
            settings->minStarSize = std::clamp(gui::Deserialize<int>(in,_remainingBytes),1,maxStarSizePixels);
            settings->maxStarSize = std::clamp(gui::Deserialize<int>(in,_remainingBytes),settings->minStarSize,maxStarSizePixels);
        }
    }
    _useStarProbeArea = false;
    _starProbeArea = {0, 0, 65535, 65535};
    if (_remainingBytes >= int(sizeof(bool) + sizeof(Rect))) {
        _useStarProbeArea = gui::Deserialize<bool>(in, _remainingBytes);
        _starProbeArea = gui::Deserialize<Rect>(in, _remainingBytes);
    }
    _highlightFoundStars = _remainingBytes >= int(sizeof(bool)) && gui::Deserialize<bool>(in, _remainingBytes);
    return true;
}

int StackerWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize()
        + 2 * sizeof(StackMode) + 2 * sizeof(float) + 3 * sizeof(bool) + 4 * sizeof(int) + sizeof(Rect);
}

void StackerWindow::ResetTasks()
{
    _completedTaskCount = 0;
    _taskReadiness = 0;
}

size_t StackerWindow::GetTaskCount(bool update)
{
    // Stacker always processes all frames at once, so it has only one task
    return 1;
}

Expected<PipelineFrame, std::string> StackerWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize,
    std::function<bool()> isCanceled)
{
    bool showInput;
    {
        std::lock_guard lock(_settingsMutex);
        showInput = !forNextElement && (_useStarProbeArea || _highlightFoundStars) && HasStarAlignment();
    }
    if(showInput || !HasInputSkyGroundMask()) return GetInputPreviewFrame(true,fullSize,isCanceled);
    std::lock_guard stackLock(_stackMutex);
    auto input=GetInput();
    if(!input) return unexpected("No input connected");
    RegionalStackSettings sky,ground;
    { std::lock_guard lock(_settingsMutex);
        sky=_skySettings;
        ground=GetGroundSettings();
    }
    try {
        auto result=StackRegionalFrames(input->GetTaskCount(),[&](size_t index) {
            if(isCanceled && isCanceled()) throw std::runtime_error("Preview canceled");
            auto frame=input->RunFrameAndReportProgress(index);
            if(!frame) throw std::runtime_error(frame.error());
            return *frame;
        },sky,ground,isCanceled);
        if(!fullSize) {
            const auto region=MainWindow::GetInstance().GetImageRegionAvail();
            const Size target=ResizeTransform::GetSizeWithPreservedRatio(
                {int(result.bitmap->GetWidth()),int(result.bitmap->GetHeight())},
                {std::max(1,int(region.width)),std::max(1,int(region.height))});
            result=TransformFrameGeometry(result,[&](IBitmapPtr bitmap){return ResizeTransform::Resize(bitmap,target);});
        }
        return result;
    } catch(const std::exception& e) { return unexpected(e.what()); }
}

REGISTER_TOOLS_ITEM( StackerWindow )

ACMB_GUI_NAMESPACE_END
