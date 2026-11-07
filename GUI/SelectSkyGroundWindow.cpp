#include "SelectSkyGroundWindow.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"

ACMB_GUI_NAMESPACE_BEGIN
SelectSkyGroundWindow::SelectSkyGroundWindow() : PipelineElementWindow("Select Sky/Ground") {}

void SelectSkyGroundWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_selectionMutex);
    UI::DragFloat("Feather width (px)", &_selection.featherWidth, 1, 0, 65535,
        "Full transition width in source-image pixels", this);
    ImGui::TextUnformatted("Horizon position");
    UI::SetTooltipIfHovered("Position of the drawn horizon within the feathered transition.", MainWindow::cMenuScaling);
    int featherFrom = int(_selection.featherFrom);
    UI::RadioButton("Top", &featherFrom, int(FeatherFrom::Top), "The horizon is the top of the transition", this);
    ImGui::SameLine();
    UI::RadioButton("Center", &featherFrom, int(FeatherFrom::Center), "The horizon is the center of the transition", this);
    ImGui::SameLine();
    UI::RadioButton("Bottom", &featherFrom, int(FeatherFrom::Bottom), "The horizon is the bottom of the transition", this);
    _selection.featherFrom = FeatherFrom(featherFrom);
    UI::Checkbox("Mask only", &_maskOnly, "White: sky. Black: ground.", this);
    UI::Checkbox("Show overlay", &_showOverlay, "Blue: sky. Orange: ground.", this);
    ImGui::TextWrapped("Click to add a point. Drag to move. Select a point and press Delete, or right-click it, to remove.");
    UI::Button("Delete selected point", {0, 0}, [&] {
        if (_selected >= 0 && _selection.points.size() > 2) {
            _selection.points.erase(_selection.points.begin() + _selected);
            _selected = -1;
        }
    }, "At least two horizon points are required", this);
    UI::Button("Reset horizon", {0, 0}, [&] {
        _selection.points = {{0, 0.5f}, {1, 0.5f}};
        _selected = -1;
    }, "Restore a horizontal horizon", this);
}

PipelineFrame SelectSkyGroundWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    source.Validate();
    source.skyMask = _maskCache.Get(GetSelection(), source.bitmap->GetWidth(),
        source.bitmap->GetHeight(), source.bitmap->GetHeight(),
        [] { return MainWindow::GetInstance().IsProcessingCancelled(); });
    return source;
}

IBitmapPtr SelectSkyGroundWindow::GetPreviewDisplayBitmap(const PipelineFrame& frame) const
{
    std::lock_guard lock(_selectionMutex);
    return _maskOnly && frame.skyMask ? frame.skyMask->Clone() : frame.bitmap;
}

Expected<PipelineFrame, std::string> SelectSkyGroundWindow::GeneratePreviewFrame(
    bool, bool fullSize, std::function<bool()> isCanceled)
{
    const auto selection = GetSelection();
    auto input = GetInputPreviewFrame(true, fullSize, isCanceled);
    if (!input) return unexpected(input.error());
    auto size = GetInput()->GetBitmapSize();
    if (!size) return unexpected(size.error());
    try {
        input->skyMask = _maskCache.Get(selection, input->bitmap->GetWidth(),
            input->bitmap->GetHeight(), size->height, isCanceled);
        return *input;
    } catch (const std::exception& e) {
        return unexpected(e.what());
    }
}

bool SelectSkyGroundWindow::DrawPreviewInteraction(ImVec2 origin, ImVec2 size)
{
    std::lock_guard lock(_selectionMutex);
    if (size.x <= 0 || size.y <= 0) return false;
    ImGui::SetCursorScreenPos(origin);
    ImGui::InvisibleButton("##HorizonEditor", size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_EnableNav);
    _previewFocused = ImGui::IsItemFocused();
    const auto mouse = ImGui::GetIO().MousePos;
    const HorizonPoint p{(mouse.x - origin.x) / size.x, (mouse.y - origin.y) / size.y};
    int nearest = -1;
    float best = 100.0f;
    for (int i = 0; i < int(_selection.points.size()); ++i) {
        const float dx = (_selection.points[i].x - p.x) * size.x;
        const float dy = (_selection.points[i].y - p.y) * size.y;
        if (dx*dx + dy*dy < best) { best = dx*dx + dy*dy; nearest = i; }
    }
    bool changed = false;
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
        _selected = nearest;
        if (_selected < 0) { _selected = _selection.Add(p); changed = _selected >= 0; }
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left) && _selected >= 0) {
        const auto before = _selection.points[_selected];
        _selection.Move(_selected, p);
        const auto after = _selection.points[_selected];
        changed |= before.x != after.x || before.y != after.y;
    }
    const bool rightClick = ImGui::IsItemClicked(ImGuiMouseButton_Right) && nearest >= 0;
    if (rightClick) _selected = nearest;
    if ((rightClick || (ImGui::IsItemFocused() && ImGui::IsKeyPressed(ImGuiKey_Delete))) &&
        _selected >= 0 && _selection.points.size() > 2) {
        _selection.points.erase(_selection.points.begin() + _selected);
        _selected = -1;
        changed = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(nearest >= 0 ? ImGuiMouseCursor_ResizeAll : ImGuiMouseCursor_Hand);
    return changed;
}

void SelectSkyGroundWindow::DrawOnPreviewImage(ImDrawList* draw, ImVec2 origin, ImVec2 size)
{
    std::lock_guard lock(_selectionMutex);
    draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    const auto screen = [&](float x, float y) { return ImVec2{origin.x + x * size.x, origin.y + y * size.y}; };
    auto inputSize = GetBitmapSize();
    const float feather = inputSize && inputSize->height > 0 ? _selection.featherWidth / inputSize->height : 0;
    if (_showOverlay && !_maskOnly) {
        const auto sky = IM_COL32(40, 130, 255, 65), ground = IM_COL32(255, 150, 40, 65);
        for (float x = 0; x < size.x; x += 2) {
            const float x2 = std::min(x + 2, size.x);
            const float h = _selection.Height((x + x2) * 0.5f / size.x);
            const float top = h - feather * _selection.FeatherAboveFraction();
            const float bottom = top + feather;
            draw->AddRectFilled(screen(x / size.x, 0), screen(x2 / size.x, std::clamp(top, 0.0f, 1.0f)), sky);
            // Clip the untrimmed gradient so transitions at image edges retain their position.
            draw->AddRectFilledMultiColor(screen(x / size.x, top), screen(x2 / size.x, bottom), sky, sky, ground, ground);
            draw->AddRectFilled(screen(x / size.x, std::clamp(bottom, 0.0f, 1.0f)), screen(x2 / size.x, 1), ground);
        }
    }
    ImVec2 previous = screen(0, _selection.points.front().y);
    for (const auto& p : _selection.points) {
        auto next = screen(p.x, p.y);
        draw->AddLine(previous, next, IM_COL32(255,255,255,255), 2);
        previous = next;
    }
    draw->AddLine(previous, screen(1, _selection.points.back().y), IM_COL32(255,255,255,255), 2);
    for (int i = 0; i < int(_selection.points.size()); ++i) {
        auto pos = screen(_selection.points[i].x, _selection.points[i].y);
        draw->AddCircleFilled(pos, 5, i == _selected ? IM_COL32(255,220,50,255) : IM_COL32(255,255,255,255));
        draw->AddCircle(pos, 6, IM_COL32(0,0,0,255));
    }
    draw->PopClipRect();
}

void SelectSkyGroundWindow::Serialize(std::ostream& out) const
{
    std::lock_guard lock(_selectionMutex);
    PipelineElementWindow::Serialize(out);
    gui::Serialize(_selection.points, out);
    gui::Serialize(_selection.featherWidth, out);
    gui::Serialize(_maskOnly, out);
    gui::Serialize(_showOverlay, out);
    gui::Serialize(_selection.featherFrom, out);
}
bool SelectSkyGroundWindow::Deserialize(std::istream& in)
{
    std::lock_guard lock(_selectionMutex);
    if (!PipelineElementWindow::Deserialize(in)) return false;
    const int count = gui::Deserialize<int>(in, _remainingBytes);
    if (count < 2 || count > _remainingBytes / int(sizeof(HorizonPoint))) return false;
    SkyGroundSelection selection;
    selection.points.clear();
    for (int i = 0; i < count; ++i) selection.points.push_back(gui::Deserialize<HorizonPoint>(in, _remainingBytes));
    if (_remainingBytes < int(sizeof(float) + 2 * sizeof(bool))) return false;
    selection.featherWidth = gui::Deserialize<float>(in, _remainingBytes);
    _maskOnly = gui::Deserialize<bool>(in, _remainingBytes);
    _showOverlay = gui::Deserialize<bool>(in, _remainingBytes);
    // Projects saved before positioning was introduced use a centered transition.
    if (_remainingBytes > 0) {
        if (_remainingBytes < int(sizeof(FeatherFrom))) return false;
        selection.featherFrom = gui::Deserialize<FeatherFrom>(in, _remainingBytes);
    }
    if (!in || !selection.Valid()) return false;
    _selection = std::move(selection);
    _selected = -1;
    return true;
}
int SelectSkyGroundWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_selectionMutex);
    return PipelineElementWindow::GetSerializedStringSize() + gui::GetSerializedStringSize(_selection.points)
        + sizeof(float) + 2 * sizeof(bool) + sizeof(FeatherFrom);
}
REGISTER_TOOLS_ITEM(SelectSkyGroundWindow);
ACMB_GUI_NAMESPACE_END
