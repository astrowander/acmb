#include "StackerWindow.h"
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
        _groundMode=(_stackMode==StackMode::Light || _stackMode==StackMode::Simple)?StackMode::LightNoAlign:_stackMode;
        _groundThreshold=_threshold;
        _hasGroundSettings=true;
    }
    DrawRegionalSettings(hasMask,_editingGround,[&](bool ground) {
        DrawSettingsControls(ground?_groundMode:_stackMode,ground?_groundThreshold:_threshold);
    });
}

void StackerWindow::DrawSettingsControls(StackMode& mode, float& threshold)
{
    ImGui::Text( "Stack Mode" );
    UI::RadioButton( "Light Frames", ( int* ) (&mode), int( StackMode::Light ), "Input images will be debayered and aligned by stars before stacking" );
    UI::RadioButton( "Light (w/o alignment)", ( int* ) (&mode), int( StackMode::LightNoAlign ), "Input images will be stacked without alignment and then debayered" );
    UI::RadioButton( "Dark/Flat Frames", ( int* ) (&mode), int( StackMode::DarkOrFlat ), "Input images will be stacked as-is, without alignment and debayerization" );
    UI::RadioButton( "Star Trails", ( int* ) (&mode), int( StackMode::StarTrails ), "Generates image with star trails" );
    UI::RadioButton( "Simple", ( int* ) (&mode), int( StackMode::Simple ), "Input images will be debayered and roughly aligned by stars before stacking" );
    
    ImGui::Separator();    
    if ( mode == StackMode::Light || mode == StackMode::Simple )
    {
        ImGui::Text( "Star Detection Threshold" );
        UI::DragFloat( "##StarDetectionThreshold", &threshold, 0.1f, 0.0f, 100.0f,
                       "A group of pixels will be recognized as a star only if their luminosity is greater than this threshold (in percents) above the median value" );
    }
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

        if (pBitmap->skyMask) {
            RegionalStackSettings sky,ground;
            { std::lock_guard lock(_settingsMutex);
                sky={_stackMode,_threshold};
                ground={_hasGroundSettings?_groundMode:
                    ((_stackMode==StackMode::Light || _stackMode==StackMode::Simple)?StackMode::LightNoAlign:_stackMode),
                    _hasGroundSettings?_groundThreshold:_threshold};
            }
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
        if ( _stackMode == StackMode::Simple )
        {
            pStacker = std::make_shared<SimpleStacker>( *pBitmap->bitmap );
        }
        else
        {
            pStacker = MainWindow::GetInstance( FontRegistry::Instance() ).isCudaEnabled() ? std::shared_ptr<BaseStacker>( new cuda::Stacker( *pBitmap->bitmap, _stackMode ) ) :
                std::shared_ptr<BaseStacker>( new Stacker( *pBitmap->bitmap, _stackMode ) );
        }
        //pStacker->SetMaxStarSize( 50.0f );
        pStacker->SetThreshold( _threshold );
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
    gui::Serialize( _stackMode, out );
    gui::Serialize( _threshold, out );
    gui::Serialize(_hasGroundSettings,out);
    gui::Serialize(_groundMode,out);
    gui::Serialize(_groundThreshold,out);
}

bool StackerWindow::Deserialize( std::istream& in )
{
    std::lock_guard lock(_settingsMutex);
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _stackMode = gui::Deserialize<StackMode>( in, _remainingBytes );
    _threshold = gui::Deserialize<float>( in, _remainingBytes );
    _groundMode=(_stackMode==StackMode::Light || _stackMode==StackMode::Simple)?StackMode::LightNoAlign:_stackMode;
    _groundThreshold=_threshold; _hasGroundSettings=false;
    if(_remainingBytes>0) {
        _hasGroundSettings=gui::Deserialize<bool>(in,_remainingBytes);
        _groundMode=gui::Deserialize<StackMode>(in,_remainingBytes);
        _groundThreshold=gui::Deserialize<float>(in,_remainingBytes);
    }
    return true;
}

int StackerWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize()
        + gui::GetSerializedStringSize( _stackMode )
        + gui::GetSerializedStringSize( _threshold ) + sizeof(bool) + sizeof(StackMode) + sizeof(float);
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

Expected<PipelineFrame, std::string> StackerWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    if(!HasInputSkyGroundMask()) return GetInputPreviewFrame(true,fullSize,isCanceled);
    std::lock_guard stackLock(_stackMutex);
    auto input=GetInput();
    if(!input) return unexpected("No input connected");
    RegionalStackSettings sky,ground;
    { std::lock_guard lock(_settingsMutex);
        sky={_stackMode,_threshold};
        ground={_hasGroundSettings?_groundMode:
            ((_stackMode==StackMode::Light || _stackMode==StackMode::Simple)?StackMode::LightNoAlign:_stackMode),
            _hasGroundSettings?_groundThreshold:_threshold};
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
