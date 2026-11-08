#include "../Tests/test.h"
#include "../GUI/DeconvWindow.h"
#include "../GUI/PipelineFrameGeometry.h"
#include "../Transforms/ResizeTransform.h"
#include "../Transforms/DebayerTransform.h"
#include "TestAppHost.h"
#include <sstream>
#include <cstring>
#include <cmath>

namespace
{
using namespace acmb;
using namespace acmb::gui;

class DeconvTestWindow : public DeconvWindow
{
public:
    using DeconvWindow::GeneratePreviewFrame;
    using DeconvWindow::ProcessFrameFromPrimaryInput;
    using DeconvWindow::GetCurrentSettings;
    void SetKeyframe(int index, Settings settings) { InsertOrAssignSettings(index, settings); }
    void SetSettings(Settings settings) { SetKeyframe(0, settings); OnPreviewedFrameNumberChanged(0); }
};

class NativePreviewSource : public PipelineElementWindow
{
public:
    PipelineFrame frame;
    bool requestedFullSize = false;
    bool requestedProcessed = false;
    int calls = 0;
    explicit NativePreviewSource(PipelineFrame value) : PipelineElementWindow("Test source"), frame(value) {}
    uint8_t GetMenuOrder() const override { return 0; }
    void DrawPipelineElementControls() override {}
    int GetPreviewedFrameNumber() const override { return 0; }
    Expected<Size, std::string> GetBitmapSize() override { return Size{int(frame.bitmap->GetWidth()), int(frame.bitmap->GetHeight())}; }
    Expected<ImageParams, std::string> GetImageParams() override { return ImageParams(frame.bitmap->GetWidth(), frame.bitmap->GetHeight(), frame.bitmap->GetPixelFormat()); }
    IBitmapPtr ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t) override { return source; }
    Expected<PipelineFrame, std::string> GeneratePreviewFrame(bool processed, bool fullSize, std::function<bool()>) override
    {
        ++calls;
        requestedFullSize = fullSize;
        requestedProcessed = processed;
        if (fullSize) return frame.CloneImage();
        return TransformFrameGeometry(frame, [](IBitmapPtr bitmap) { return ResizeTransform::Resize(bitmap, {12, 8}); });
    }
};

PipelineFrame MakeNativeFrame()
{
    auto bitmap = IBitmap::Create(96, 64, PixelFormat::Gray16);
    auto mask = IBitmap::Create(96, 64, PixelFormat::Gray16);
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 96; ++x)
        {
            const double dx = double(x) - 40, dy = double(y) - 32;
            bitmap->SetChannel(x, y, 0, uint32_t(1000 + 10000 * std::exp(-(dx * dx + dy * dy) / 4) + 0.5));
            mask->SetChannel(x, y, 0, x < 48 ? 65535 : 0);
        }
    bitmap->SetCameraSettings(std::make_shared<CameraSettings>());
    return {bitmap, mask};
}

bool SamePixels(IBitmapPtr a, IBitmapPtr b)
{
    return a && b && a->GetWidth() == b->GetWidth() && a->GetHeight() == b->GetHeight()
        && a->GetPixelFormat() == b->GetPixelFormat() && a->GetByteSize() == b->GetByteSize()
        && std::memcmp(a->GetPlanarScanline(0), b->GetPlanarScanline(0), a->GetByteSize()) == 0;
}
}

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(DeconvWindow)

BEGIN_TEST(PreviewAlwaysUsesNativeResolution)
TestAppHost host;
for (bool downstream : {false, true})
    for (bool fullSize : {false, true})
    {
        auto frame = MakeNativeFrame();
        auto original = frame.CloneImage();
        auto source = std::make_shared<NativePreviewSource>(frame);
        DeconvTestWindow tool;
        tool.SetInput(source);
        DeconvTransform::Settings settings;
        settings._background[0] = 1000;
        tool.SetSettings(settings);
        const auto preview = tool.GeneratePreviewFrame(downstream, fullSize, [] { return false; });
        EXPECT_TRUE(preview.has_value());
        EXPECT_TRUE(source->requestedFullSize && source->requestedProcessed);
        const auto exported = tool.ProcessFrameFromPrimaryInput(frame, 0);
        if (preview)
        {
            EXPECT_TRUE(SamePixels(preview->bitmap, exported.bitmap));
            EXPECT_TRUE(preview->skyMask == frame.skyMask);
            EXPECT_TRUE(preview->bitmap->GetCameraSettings() == frame.bitmap->GetCameraSettings());
        }
        EXPECT_TRUE(SamePixels(frame.bitmap, original.bitmap));
    }
END_TEST

BEGIN_TEST(PreviewCancellationAndMissingInput)
TestAppHost host;
DeconvTestWindow tool;
auto missing = tool.GeneratePreviewFrame(false, false, [] { return false; });
EXPECT_TRUE(!missing.has_value());
auto source = std::make_shared<NativePreviewSource>(MakeNativeFrame());
tool.SetInput(source);
auto canceled = tool.GeneratePreviewFrame(false, false, [] { return true; });
EXPECT_TRUE(!canceled.has_value());
EXPECT_EQ(0, source->calls);
END_TEST

BEGIN_TEST(SettingsAndKeyframesSurviveSerialization)
TestAppHost host;
DeconvTestWindow tool;
DeconvTransform::Settings first{17, 3, 35, 4, 0.25, {100, 200, 300}};
DeconvTransform::Settings last{23, 7, 45, 10, 0.75, {300, 400, 500}};
first._psfCovarianceStep = 0.1; first._psfMemoryLimitMB = 16;
last._psfCovarianceStep = 0.2; last._psfMemoryLimitMB = 32;
tool.SetSettings(first);
tool.SetKeyframe(10, last);
std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
tool.Serialize(stream);
EXPECT_EQ(size_t(tool.GetSerializedStringSize() + sizeof(int)), stream.str().size());
DeconvTestWindow restored;
EXPECT_TRUE(restored.Deserialize(stream));
const auto current = restored.GetCurrentSettings();
EXPECT_TRUE(current._background == first._background && current._intensity == first._intensity && current._thresholdPercents == first._thresholdPercents);
EXPECT_EQ(first._psfCovarianceStep, current._psfCovarianceStep);
EXPECT_EQ(first._psfMemoryLimitMB, current._psfMemoryLimitMB);
EXPECT_TRUE((restored.GetKeyframeNumbers() == std::vector<int>{0, 10}));
auto frame = MakeNativeFrame();
const auto result = restored.ProcessFrameFromPrimaryInput(frame, 5);
const auto expected = DeconvTransform::ApplyTransform(frame.bitmap, DeconvTransform::Interpolate(first, last, 0.5));
EXPECT_TRUE(SamePixels(expected, result.bitmap));
EXPECT_TRUE(result.skyMask == frame.skyMask);
END_TEST

BEGIN_TEST(ToolIsRegisteredInCleanup)
const auto& tools = gui::MenuItemsHolder::GetInstance().GetItems().at("Tools");
EXPECT_TRUE(tools.contains(18));
if (tools.contains(18))
{
    EXPECT_EQ(std::string("Deconvolution"), tools.at(18)->caption);
    EXPECT_TRUE(tools.at(18)->presentation.group == gui::ToolGroup::Cleanup);
}
END_TEST

BEGIN_TEST(BayerInputKeepsMaskAndCamera)
TestAppHost host;
auto bitmap = IBitmap::Create(16, 16, PixelFormat::Bayer16);
for (uint32_t y = 0; y < 16; ++y)
    for (uint32_t x = 0; x < 16; ++x)
        bitmap->SetChannel(x, y, 0, 1000 + x * 50 + y * 25);
auto camera = std::make_shared<CameraSettings>();
bitmap->SetCameraSettings(camera);
auto mask = IBitmap::Create(16, 16, PixelFormat::Gray16);
DeconvTestWindow tool;
DeconvTransform::Settings settings;
settings._iterations = 0;
tool.SetSettings(settings);
const auto result = tool.ProcessFrameFromPrimaryInput({bitmap, mask}, 0);
EXPECT_TRUE(result.bitmap->GetPixelFormat() == PixelFormat::RGB48);
EXPECT_TRUE(result.skyMask == mask);
EXPECT_TRUE(result.bitmap->GetCameraSettings() == camera);
EXPECT_TRUE(SamePixels(result.bitmap, DebayerTransform::Debayer(bitmap, camera)));
END_TEST

BEGIN_TEST(LegacySettingsKeepOriginalPSFPrecision)
TestAppHost host;
struct LegacySettings
{
    double threshold = 10;
    int minStarSize = 5, maxStarSize = 25, iterations = 8;
    double intensity = 1;
    std::array<double, 3> background{};
};
const std::string name = "Deconvolution##Legacy";
const LegacySettings settings;
const std::map<int, LegacySettings> track{{0, settings}, {10, settings}};
const int size = gui::GetSerializedStringSize(name) + gui::GetSerializedStringSize(settings) + gui::GetSerializedStringSize(track);
std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
gui::Serialize(size, stream);
gui::Serialize(name, stream);
gui::Serialize(settings, stream);
gui::Serialize(track, stream);
DeconvTestWindow restored;
EXPECT_TRUE(restored.Deserialize(stream));
EXPECT_NEAR(0.001, restored.GetCurrentSettings()._psfCovarianceStep, 1e-12);
EXPECT_TRUE((restored.GetKeyframeNumbers() == std::vector<int>{0, 10}));
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END
