#include "LevelsWindow.h"
#include "Serializer.h"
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
    ImGui::PushStyleVar( ImGuiStyleVar_CellPadding, ImVec2( 3.0f, 3.0f ) );

    ImGui::BeginTable( "##LevelsSettings", 4, ImGuiTableFlags_SizingFixedFit );
    
    const float colWidth = std::max(35.0f,
        (ImGui::GetContentRegionAvail().x - 10 - 8 * ImGui::GetStyle().CellPadding.x) / 3);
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
    UI::DragFloat( "##LMin", &_levelsSettings.levels[0].min, 0.0001f, 0.0f, 1.0f, "Minimum value of the input image", this);
    ImGui::TableNextColumn();
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
    ImGui::SetNextItemWidth( colWidth );
    UI::DragFloat( "##LGamma", &_levelsSettings.levels[0].gamma, 0.0001f, 0.1f, 10.0f, "Gamma", this );
    ImGui::TableNextColumn();
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
    ImGui::SetNextItemWidth( colWidth );
    UI::DragFloat( "##LMax", &_levelsSettings.levels[0].max, 0.0001f, 0.0f, 1.0f, "Maximum value of the input image", this );


    if ( _levelsSettings.adjustChannels )
    {
        ImGui::TableNextColumn();
        ImGui::Text( "R" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RMin", &_levelsSettings.levels[1].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RGamma", &_levelsSettings.levels[1].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##RMax", &_levelsSettings.levels[1].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );
       

        ImGui::TableNextColumn();
        ImGui::Text( "G" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GMin", &_levelsSettings.levels[2].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GGamma", &_levelsSettings.levels[2].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##GMax", &_levelsSettings.levels[2].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );


        ImGui::TableNextColumn();
        ImGui::Text( "B" );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BMin", &_levelsSettings.levels[3].min, 0.001f, 0.0f, 1.0f, "Minimum value of the input image", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BGamma", &_levelsSettings.levels[3].gamma, 0.001f, 0.1f, 10.0f, "Gamma", this );
        ImGui::TableNextColumn();

        ImGui::SetCursorPosY( ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y );
        ImGui::SetNextItemWidth( colWidth );
        UI::DragFloat( "##BMax", &_levelsSettings.levels[3].max, 0.001f, 0.0f, 1.0f, "Maximum value of the input image", this );
    }
    ImGui::EndTable();

    UI::Checkbox( "Adjust Channels", &_levelsSettings.adjustChannels, "Adjust the channels of the input image", this );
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
    auto pInputBitmapOrErr = GetInput()->GeneratePreviewBitmap(true, true, [](){ return false; });
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    auto pInputBitmap = pInputBitmapOrErr.value();
    
    try
    {
        _levelsSettings = LevelsTransform::GetAutoSettings( pInputBitmap, _levelsSettings.adjustChannels );
    }
    catch ( const std::exception& ex )
    {
        return unexpected( ex.what() );
    }

    return {};
}

void LevelsWindow::OnPreviewedFrameNumberChanged(int val)
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged(val);
    _levelsSettings = GetInterpolatedSettings(GetPreviewedFrameNumber());
}

void LevelsWindow::OnKeyframeCommited()
{
    InsertOrAssignSettings(GetPreviewedFrameNumber(), _levelsSettings);
}

void LevelsWindow::Serialize( std::ostream& out ) const
{
    PipelineElementWindow::Serialize( out );
    gui::Serialize( _levelsSettings, out );
    SettingsInterpolationUser<LevelsTransform>::Serialize(out);
}

bool LevelsWindow::Deserialize( std::istream& in )
{
    if ( !PipelineElementWindow::Deserialize( in ) ) return false;
    _levelsSettings = gui::Deserialize<decltype(_levelsSettings)>( in, _remainingBytes );
    SettingsInterpolationUser<LevelsTransform>::Deserialize(in, _remainingBytes);
    return true;
}

int LevelsWindow::GetSerializedStringSize() const
{
    return PipelineElementWindow::GetSerializedStringSize() 
    + gui::GetSerializedStringSize( _levelsSettings )
    + SettingsInterpolationUser<LevelsTransform>::GetSerializedStringSize();
}

Expected<PipelineFrame, std::string> LevelsWindow::GeneratePreviewFrame(bool forNextElement, bool fullSize, std::function<bool()> isCanceled)
{
    auto pInput = GetInput();
    if ( !pInput )
        return unexpected("No input connected");

    auto pInputBitmapOrErr = GetInputPreviewFrame(true, fullSize, isCanceled);
    if ( !pInputBitmapOrErr )
        return unexpected(pInputBitmapOrErr.error());

    auto pInputBitmap = pInputBitmapOrErr->bitmap;
    return pInputBitmapOrErr->WithBitmap(LevelsTransform::ApplyLevels(pInputBitmap, _levelsSettings));
}

IBitmapPtr LevelsWindow::ProcessBitmapFromPrimaryInput( IBitmapPtr pSource, size_t frameIndex)
{
    auto interpolatedSettings = GetInterpolatedSettings(int(frameIndex));

    if ( pSource->GetPixelFormat() == PixelFormat::Bayer16 )
    {
        pSource = DebayerTransform::Debayer(pSource, pSource->GetCameraSettings());
    }

    return LevelsTransform::ApplyLevels( pSource, interpolatedSettings);
}

REGISTER_TOOLS_ITEM( LevelsWindow );

ACMB_GUI_NAMESPACE_END
