#include "../Tests/test.h"
#include "../GUI/DeconvWindow.h"
#include "../GUI/PipelineFrameGeometry.h"
#include "../Transforms/ResizeTransform.h"
#include "../Transforms/DebayerTransform.h"
#include "TestAppHost.h"
#include "../GUI/SettingsInterpolationUser.h"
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
    using DeconvWindow::PickBackground;
    void SetSettings(Settings settings)
    {
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        const std::string name = "Deconvolution";
        gui::Serialize(int(gui::GetSerializedStringSize(name) + sizeof(int) + sizeof(Settings)), stream);
        gui::Serialize(name, stream);
        gui::Serialize(-0x44435635, stream);
        gui::Serialize(settings, stream);
        if (!Deserialize(stream)) throw std::runtime_error("Cannot set test settings");
    }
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

BEGIN_TEST(GlobalSettingsSurviveSerializationAndFrameChanges)
TestAppHost host;
auto source = std::make_shared<NativePreviewSource>(MakeNativeFrame());
DeconvTestWindow tool;
tool.SetInput(source);
DeconvTransform::Settings settings{17, 3, 35, 4, 0.25, {100, 200, 300}};
settings._psfCovarianceStep = 0.125;
settings._targetSigma = 1.7;
tool.SetSettings(settings);
EXPECT_TRUE(dynamic_cast<ISettingsInterpolationUser*>(static_cast<PipelineElementWindow*>(&tool)) == nullptr);
std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
tool.Serialize(stream);
EXPECT_EQ(size_t(tool.GetSerializedStringSize() + sizeof(int)), stream.str().size());
DeconvTestWindow restored;
restored.SetInput(source);
EXPECT_TRUE(restored.Deserialize(stream));
restored.OnPreviewedFrameNumberChanged(10);
const auto current = restored.GetCurrentSettings();
EXPECT_TRUE(current._background == settings._background && current._intensity == settings._intensity);
EXPECT_EQ(settings._psfCovarianceStep, current._psfCovarianceStep);
EXPECT_EQ(settings._targetSigma, current._targetSigma);
auto frame = MakeNativeFrame();
const auto expected = DeconvTransform::ApplyTransform(frame.bitmap, settings);
for (size_t index : {size_t(0), size_t(5), size_t(10)})
{
    const auto result = restored.ProcessFrameFromPrimaryInput(frame, index);
    EXPECT_TRUE(SamePixels(expected, result.bitmap));
    EXPECT_TRUE(result.skyMask == frame.skyMask);
}
const auto preview = restored.GeneratePreviewFrame(false, false, [] { return false; });
EXPECT_TRUE(preview.has_value());
if (preview) { EXPECT_TRUE(SamePixels(expected, preview->bitmap)); }
END_TEST

BEGIN_TEST(PreviousKeyframesAreDiscarded)
TestAppHost host;
struct PreCircularSettings
{
    double threshold = 10;
    int minStarSize = 5, maxStarSize = 25, iterations = 8;
    double intensity = 1;
    std::array<double, 3> _background{};
    double _psfCovarianceStep = 0.25;
};
PreCircularSettings current;
current._psfCovarianceStep = 0.125;
current._background = {123, 456, 789};
PreCircularSettings oldKeyframe;
oldKeyframe._psfCovarianceStep = 0.9;
const std::map<int, PreCircularSettings> track{{0, oldKeyframe}, {10, oldKeyframe}};
const std::string name = "Deconvolution";
for (int version : {-0x44435633, -0x44435634})
{
    const bool hasKeyframes = version == -0x44435633;
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    const int size = int(gui::GetSerializedStringSize(name) + sizeof(int) + sizeof(current))
        + (hasKeyframes ? gui::GetSerializedStringSize(track) : 0);
    gui::Serialize(size, stream);
    gui::Serialize(name, stream);
    gui::Serialize(version, stream);
    gui::Serialize(current, stream);
    if (hasKeyframes) gui::Serialize(track, stream);
    DeconvTestWindow restored;
    EXPECT_TRUE(restored.Deserialize(stream));
    EXPECT_EQ(current._psfCovarianceStep, restored.GetCurrentSettings()._psfCovarianceStep);
    EXPECT_TRUE(current._background == restored.GetCurrentSettings()._background);
    EXPECT_EQ(1.0, restored.GetCurrentSettings()._targetSigma);
    EXPECT_EQ(std::streampos(stream.str().size()), stream.tellg());
}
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
END_TEST

BEGIN_TEST(PreviousSettingsDiscardSavedMemoryCap)
TestAppHost host;
struct PreviousSettings
{
    double threshold = 17;
    int minStarSize = 3, maxStarSize = 35, iterations = 4;
    double intensity = 0.25;
    std::array<double, 3> background{100, 200, 300};
    double step = 0.125;
    int memoryLimitMB = 16;
};
const PreviousSettings settings;
const std::string name = "Deconvolution";
const std::map<int, PreviousSettings> track{{0, settings}, {10, settings}};
const int size = gui::GetSerializedStringSize(name) + sizeof(int) + gui::GetSerializedStringSize(settings) + gui::GetSerializedStringSize(track);
std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
gui::Serialize(size, stream);
gui::Serialize(name, stream);
gui::Serialize(-0x44435632, stream);
gui::Serialize(settings, stream);
gui::Serialize(track, stream);
DeconvTestWindow restored;
EXPECT_TRUE(restored.Deserialize(stream));
EXPECT_EQ(settings.step, restored.GetCurrentSettings()._psfCovarianceStep);
EXPECT_TRUE(settings.background == restored.GetCurrentSettings()._background);
END_TEST

BEGIN_TEST(BackgroundPickerSamplesNativeInput)
TestAppHost host;
for (auto format : {PixelFormat::Gray8, PixelFormat::Gray16, PixelFormat::RGB24, PixelFormat::RGB48, PixelFormat::Bayer16})
{
    auto bitmap = IBitmap::Create(96, 64, format);
    bitmap->SetCameraSettings(std::make_shared<CameraSettings>());
    for (uint32_t y = 0; y < 64; ++y)
        for (uint32_t x = 0; x < 96; ++x)
            for (uint32_t c = 0; c < ChannelCount(format); ++c)
                bitmap->SetChannel(x, y, c, x + y + c * 30);
    auto source = std::make_shared<NativePreviewSource>(PipelineFrame{bitmap, nullptr});
    DeconvTestWindow tool;
    tool.SetInput(source);
    EXPECT_TRUE(tool.PickBackground(0.5f, 0.5f).has_value());
    EXPECT_TRUE(source->requestedFullSize && source->requestedProcessed);
    const auto expected = format == PixelFormat::Bayer16 ? DebayerTransform::Debayer(bitmap, bitmap->GetCameraSettings()) : bitmap;
    const auto settings = tool.GetCurrentSettings();
    for (uint32_t c = 0; c < ChannelCount(expected->GetPixelFormat()); ++c)
    {
        EXPECT_EQ(double(expected->GetChannel(48, 32, c)), settings._background[c]);
    }
    EXPECT_TRUE(!tool.PickBackground(1, 0).has_value());
    EXPECT_TRUE(tool.GetCurrentSettings()._background == settings._background);
}
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END
