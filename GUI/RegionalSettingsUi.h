#pragma once
#include "imgui.h"

namespace acmb::gui
{
template<class Draw>
void DrawRegionalSettings(bool hasMask, bool& editingGround, Draw draw)
{
    if (!hasMask) { editingGround = false; draw(false); return; }
    if (ImGui::BeginTabBar("##SkyGroundSettings")) {
        if (ImGui::BeginTabItem("Sky")) {
            editingGround = false;
            ImGui::PushID("Sky");
            draw(false);
            ImGui::PopID();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Ground")) {
            editingGround = true;
            ImGui::PushID("Ground");
            draw(true);
            ImGui::PopID();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}
}
