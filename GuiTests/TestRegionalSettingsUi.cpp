#include "../Tests/test.h"
#include "../GUI/RegionalSettingsUi.h"
#include "TestAppHost.h"

namespace
{
struct RegionalInspector
{
    acmb::tests::TestAppHost host;
    bool hasMask=false, ground=false, locked=false;
    int skyValue=10,groundValue=20;
    ImVec2 tabOrigin{},button{};
    void Draw() {
        ImGui::SetNextWindowPos({0,0}); ImGui::SetNextWindowSize({500,350});
        ImGui::Begin("Regional inspector",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoSavedSettings);
        tabOrigin=ImGui::GetCursorScreenPos();
        ImGui::BeginDisabled(locked);
        acmb::gui::DrawRegionalSettings(hasMask,ground,[&](bool editingGround) {
            if(ImGui::Button("Increment")) ++(editingGround?groundValue:skyValue);
            const auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();
            button={(a.x+b.x)/2,(a.y+b.y)/2};
        });
        ImGui::EndDisabled(); ImGui::End();
    }
    void Frame() { host.RenderFrame([&]{Draw();}); }
    void Click(ImVec2 position) { host.Click(position,[&]{Draw();}); }
    void SelectGround() {
        const auto& style=ImGui::GetStyle();
        Click({tabOrigin.x+ImGui::CalcTextSize("Sky").x+style.FramePadding.x*2+style.ItemInnerSpacing.x+20,
            tabOrigin.y+style.FramePadding.y+ImGui::GetFontSize()/2});
    }
};
}

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(RegionalSettingsUi)
BEGIN_TEST(NoMaskKeepsSingleSettingsPanel)
    RegionalInspector inspector;
    inspector.ground=true;
    inspector.Frame();inspector.Frame();
    EXPECT_TRUE(!inspector.ground);
    inspector.Click(inspector.button);
    EXPECT_EQ(inspector.skyValue,11);
    EXPECT_EQ(inspector.groundValue,20);
END_TEST
BEGIN_TEST(SkyAndGroundTabsEditIndependentSettings)
    RegionalInspector inspector;
    inspector.hasMask=true;
    inspector.Frame();inspector.Frame();
    inspector.Click(inspector.button);
    EXPECT_EQ(inspector.skyValue,11);
    inspector.SelectGround();inspector.Frame();
    EXPECT_TRUE(inspector.ground);
    inspector.Click(inspector.button);
    EXPECT_EQ(inspector.groundValue,21);
    EXPECT_EQ(inspector.skyValue,11);
    inspector.hasMask=false;inspector.Frame();
    EXPECT_TRUE(!inspector.ground);
    inspector.Click(inspector.button);
    EXPECT_EQ(inspector.skyValue,12);
    EXPECT_EQ(inspector.groundValue,21);
END_TEST
BEGIN_TEST(InspectorLockDisablesRegionControls)
    RegionalInspector inspector;
    inspector.hasMask=true;
    inspector.Frame();inspector.Frame();
    inspector.SelectGround();inspector.Frame();
    inspector.locked=true;inspector.Frame();
    inspector.Click(inspector.button);
    EXPECT_EQ(inspector.skyValue,10);
    EXPECT_EQ(inspector.groundValue,20);
END_TEST
END_SUITE
ACMB_TESTS_NAMESPACE_END
