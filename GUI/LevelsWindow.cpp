#include "LevelsWindow.h"
#include "Serializer.h"
#include "RegionalSettingsUi.h"
#include "RegionalProcessing.h"
#include "MainWindow.h"
#include "ImGuiHelpers.h"
#include "./../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

LevelsWindow::LevelsWindow(  )
: PipelineElementWindow( "Levels" )
, SettingsInterpolationUser<LevelsTransform>(this, LevelsTransform::Settings{})
{   
}

void LevelsWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_settingsMutex);
    const bool hasMask = HasInputSkyGroundMask();
    if (hasMask && !_hasGroundSettings) {
        _groundSettings = _levelsSettings;
        InitializeGroundKeyframes();
        _hasGroundSettings = true;
    }
    DrawRegionalSettings(hasMask, _editingGround, [&](bool ground) {
        DrawSettingsControls(ground ? _groundSettings : _levelsSettings);
    });
}

void LevelsWindow::DrawSettingsControls(LevelsTransform::Settings& settings)
{
    ImGui::PushStyleVar( ImGuiStyleVar_CellPadding, ImVec2( 3.0f, 3.0f ) );

    ImGui::BeginTable( "##LevelsSettings", 4, ImGuiTableFlags_SizingFixedFit );
    
    const float availableColumnWidth =
        (ImGui::GetContentRegionAvail().x - 10 - 8 * ImGui::GetStyle().CellPadding.x) / 3;
    const float colWidth = std::clamp(availableColumnWidth, 1.0f, ImGui::CalcItemWidth());
    ImGui::TableSetupColumn( "##Channel", ImGuiTableColumnFlags_WidthFixed, 10 );
    ImGui::TableSetupColumn( "Min", ImGuiTableColumnFlags_WidthFixed, colWidth );
    ImGui::TableSetupColumn( "Gamma", ImGuiTableColumnFlags_WidthFixed, colWidth );
    ImGui::TableSetupColumn( "Max", ImGuiTableColumnFlags_WidthFixed, colWidth );

    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + ( colWidth - ImGui::CalcTextSize("Min").x ) * 0.5f );
    ImGui::Text( "Min" );
    ImGui::TableNextColumn();
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + (colWidth - ImGui::CalcTextSize( "Gam" ).x) * 0.5f );
    ImGui::Text( "Gam" );
    ImGui::TableNextColumn();
    ImGui::SetCursorPosX( ImGui::GetCursorPosX() + (colWidth - ImGui::CalcTextSize( "Max" ).x) * 0.5f );
    ImGui::Text( "Max" );

    ImGui::TableNextColumn();    
    ImGui::Text( "L" );
    ImGui::TableNextColumn();
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
    ImGui::SetNextItemWidth( colWidth );
    UI::DragFloat( "##LMin", &settings.levels[0].min, 0.0001f, 0.0f, 1.0f, "Minimum value of the input image", this);
    ImGui::TableNextColumn();
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
    ImGui::SetNextItemWidth( colWidth );
    UI::DragFloat( "##LGamma", &settings.levels[0].gamma, 0.0001f, 0.1f, 10.0f, "Gamma", this );
    ImGui::TableNextColumn();
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
    ImGui::SetNextItemWidth( colWidth );
    UI::DragFloat( "##LMax", &settings.levels[0].max, 0.0001f, 0.0f, 1.0f, "Maximum value of the input image", this );


    if ( settings.adjustChannels )
    {
        ImGui::TableNextColumn();
        ImGui::Text( "R" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RMin", &settings.levels[1].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RGamma", &settings.levels[1].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RMax", &settings.levels[1].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );
       

        ImGui::TableNextColumn();
        ImGui::Text( "G" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GMin", &settings.levels[2].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GGamma", &settings.levels[2].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GMax", &settings.levels[2].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );


        ImGui::TableNextColumn();
        ImGui::Text( "B" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BMin", &settings.levels[3].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BGamma", &settings.levels[3].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BMax", &settings.levels[3].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );
    }
    ImGui::EndTable();

    UI::Checkbox( "Adjust Channels", &settings.adjustChannels, "Adjust the channels of the input image", this );
    UI::Button( "Auto Levels", { -1, 0 }, [&]
    {
        auto& mainWindow = MainWindow::GetInstance( FontRegistry::Instance() );
        mainWindow.LockInterface();
        auto res = AutoAdjustLevels();
        mainWindow.UnlockInterface();
        if ( !res )
        {
            _showError = true;
            _error = res.error();
            return;
        }
    }, "Automatically adjust levels", this );

    ImGui::PopStyleVar();
}

Expected<void, std::string> LevelsWindow::AutoAdjustLevels()
{
    const auto input = GetInput();
    if (!input) return unexpected("No input connected");
    auto frame = input->GetCachedPreviewFrame(true, true, [] { return false; });
    if (!frame) return unexpected(frame.error());
    try {
        if (frame->bitmap->GetPixelFormat() == PixelFormat::Bayer16)
            frame->bitmap = DebayerTransform::Debayer(frame->bitmap, frame->bitmap->GetCameraSettings());
        std::lock_guard lock(_settingsMutex);
        const bool ground = IsGroundSettingsActive();
        auto& settings = ground ? _groundSettings : _levelsSettings;
        settings = AutoLevelsForRegion(frame->bitmap, frame->skyMask, ground, settings.adjustChannels);
    } catch (const std::exception& ex) { return unexpected(ex.what()); }
    return {};
}

void LevelsWindow::OnPreviewedFrameNumberChanged(int val)
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged(val);
    std::lock_guard lock(_settingsMutex);
    _levelsSettings = GetInterpolatedSettings(GetPreviewedFrameNumber());
    if (_hasGroundSettings) _groundSettings = GetGroundInterpolatedSettings(GetPreviewedFrameNumber());
}

void LevelsWindow::OnKeyframeCommited()
{
    std::lock_guard lock(_settingsMutex);
    if (IsGroundSettingsActive()) InsertOrAssignGroundSettings(GetPreviewedFrameNumber(), _groundSettings);
    else InsertOrAssignSettings(GetPreviewedFrameNumber(), _levelsSettings);
}

void LevelsWindow::Serialize( std::ostream& out ) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _levelsSettings, out );
    SettingsInterpolationUser<LevelsTransform>::Serialize(out);
    gui::Serialize(_hasGroundSettings, out);
    gui::Serialize(_groundSettings, out);
    SerializeGroundKeyframes(out);
}

bool LevelsWindow::Deserialize( std::istream& in )
{
    std::lock_guard lock(_settingsMutex);
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _levelsSettings = gui::Deserialize<decltype(_levelsSettings)>( in, _remainingBytes );
    SettingsInterpolationUser<LevelsTransform>::Deserialize(in, _remainingBytes);
    _groundSettings = _levelsSettings;
    InitializeGroundKeyframes();
    _hasGroundSettings = false;
    if (_remainingBytes > 0) {
        _hasGroundSettings = gui::Deserialize<bool>(in, _remainingBytes);
        _groundSettings = gui::Deserialize<LevelsTransform::Settings>(in, _remainingBytes);
        DeserializeGroundKeyframes(in, _remainingBytes);
    }
    return true;
}

int LevelsWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize() 
    + gui::GetSerializedStringSize( _levelsSettings )
    + SettingsInterpolationUser<LevelsTransform>::GetSerializedStringSize()
    + sizeof(bool) + gui::GetSerializedStringSize(_groundSettings) + GetGroundKeyframesSerializedSize();
}

Expected<PipelineFrame, std::string> LevelsWindow::GeneratePreviewFrame(bool, bool fullSize,
    std::function<bool()> isCanceled)
{
    auto input = GetInputPreviewFrame(true, fullSize, isCanceled);
    if (!input) return unexpected(input.error());
    LevelsTransform::Settings sky, ground;
    { std::lock_guard lock(_settingsMutex); sky = _levelsSettings; ground = _hasGroundSettings ? _groundSettings : sky; }
    return ApplyRegionalSettings(*input, sky, ground);
}

PipelineFrame LevelsWindow::ApplyRegionalSettings(PipelineFrame source, LevelsTransform::Settings sky, LevelsTransform::Settings ground)
{
    source.Validate();
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16) {
        const auto camera = source.bitmap->GetCameraSettings();
        source.bitmap = DebayerTransform::Debayer(source.bitmap, camera);
        source.bitmap->SetCameraSettings(camera);
    }
    return ApplyRegionalTransform(source,
        [&](IBitmapPtr bitmap) { return LevelsTransform::ApplyLevels(bitmap, sky); },
        [&](IBitmapPtr bitmap) { return LevelsTransform::ApplyLevels(bitmap, ground); });
}

PipelineFrame LevelsWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex)
{
    bool hasGround;
    { std::lock_guard lock(_settingsMutex); hasGround = _hasGroundSettings; }
    const auto sky = GetInterpolatedSettings(int(frameIndex));
    return ApplyRegionalSettings(source, sky, hasGround ? GetGroundInterpolatedSettings(int(frameIndex)) : sky);
}

IBitmapPtr LevelsWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

REGISTER_TOOLS_ITEM( LevelsWindow );

ACMB_GUI_NAMESPACE_END
