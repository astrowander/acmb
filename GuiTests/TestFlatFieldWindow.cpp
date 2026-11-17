#include "../Tests/test.h"
#include "../Codecs/Ser/SerEncoder.h"
#include "../GUI/FlatFieldWindow.h"
#include "../GUI/ImageReaderWindow.h"
#include "../GUI/ImageWriterWindow.h"
#include "../GUI/MainWindow.h"
#include "../GUI/Serializer.h"
#include "../Transforms/BitmapDivisor.h"
#include "../Transforms/Converter.h"
#include "../Transforms/ResizeTransform.h"
#include "TestAppHost.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <sstream>

namespace
{
using namespace acmb;
using namespace acmb::gui;

struct TestFiles
{
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("acmb-flat-field-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    TestFiles() { std::filesystem::create_directory(directory); }
    ~TestFiles()
    {
        std::error_code error;
        for (const auto* name : {"lights.ser", "first.ser", "second.ser", "flat.ser"})
            std::filesystem::remove(directory / name, error);
        std::filesystem::remove(directory, error);
    }

    std::string Save(const char* name, std::initializer_list<IBitmapPtr> frames) const
    {
        const auto path = (directory / name).string();
        SerEncoder encoder;
        encoder.Attach(path);
        for (const auto& frame : frames)
            encoder.WriteBitmap(frame);
        encoder.SetTotalFrames(uint32_t(frames.size()));
        encoder.Detach();
        return path;
    }
};

IBitmapPtr MakeFrame(PixelFormat format, int left, int right, uint32_t width = 96)
{
    auto bitmap = IBitmap::Create(width, 64, format);
    for (uint32_t y = 0; y < bitmap->GetHeight(); ++y)
        for (uint32_t x = 0; x < width; ++x)
            for (uint32_t ch = 0; ch < ChannelCount(format); ++ch)
                bitmap->SetChannel(x, y, ch, (x < width / 2 ? left : right) + 20 * ch + y % 5);
    return bitmap;
}

bool SetFiles(PipelineElementWindow& tool, const std::vector<std::string>& paths,
    const std::vector<int>& starts, int count, int selected, std::optional<float> intensity = {})
{
    const auto name = tool.GetDisplayName();
    const std::string directory = ".";
    const int bytes = gui::GetSerializedStringSize(name) + gui::GetSerializedStringSize(paths) +
        gui::GetSerializedStringSize(starts) + 2 * sizeof(int) + gui::GetSerializedStringSize(directory) +
        (intensity ? sizeof(float) : 0) + sizeof(uint8_t);
    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    gui::Serialize(bytes, stream);
    gui::Serialize(name, stream);
    gui::Serialize(paths, stream);
    gui::Serialize(starts, stream);
    gui::Serialize(count, stream);
    gui::Serialize(selected, stream);
    gui::Serialize(directory, stream);
    if (intensity)
        gui::Serialize(*intensity, stream);
    gui::Serialize(uint8_t(0), stream);
    return tool.Deserialize(stream);
}

bool SamePixels(const IBitmapPtr& a, const IBitmapPtr& b)
{
    return a && b && a->GetWidth() == b->GetWidth() && a->GetHeight() == b->GetHeight() &&
        a->GetPixelFormat() == b->GetPixelFormat() &&
        std::memcmp(a->GetPlanarScanline(0), b->GetPlanarScanline(0), a->GetByteSize()) == 0;
}
}

ACMB_TESTS_NAMESPACE_BEGIN
BEGIN_SUITE(FlatFieldWindow)

BEGIN_TEST(BayerPreviewMatchesSelectedExportWithOneOrTwoFlats)
    TestAppHost host;
    TestFiles files;
    auto reader = std::make_shared<ImageReaderWindow>();
    FlatFieldWindow tool;
    tool.SetInput(reader);

    const auto lights = files.Save("lights.ser", {
        MakeFrame(PixelFormat::Bayer16, 2000, 2500), MakeFrame(PixelFormat::Bayer16, 7500, 8500)});
    const auto first = files.Save("first.ser", {MakeFrame(PixelFormat::Bayer16, 10000, 20000)});
    const auto second = files.Save("second.ser", {MakeFrame(PixelFormat::Bayer16, 20000, 10000)});
    EXPECT_TRUE(SetFiles(*reader, {lights}, {0}, 2, 1));
    EXPECT_TRUE(SetFiles(tool, {first}, {0}, 1, 0, 70.0f));

    const auto canceled = tool.GetCachedPreviewFrame(false, true, [] { return true; });
    EXPECT_TRUE(!canceled);
    const auto preview = tool.GetCachedPreviewFrame(false, true, {});
    EXPECT_TRUE(preview.has_value());
    EXPECT_EQ(size_t(0), reader->GetCompletedTaskCount());
    EXPECT_EQ(size_t(0), tool.GetCompletedTaskCount());
    const auto processed = tool.RunFrameAndReportProgress(1);
    EXPECT_TRUE(processed.has_value());
    if (preview && processed)
        EXPECT_TRUE(SamePixels(preview->bitmap, Converter::Convert(processed->bitmap, PixelFormat::RGB48)));

    EXPECT_TRUE(SetFiles(tool, {first, second}, {0, 1}, 2, 0, 70.0f));
    const auto updated = tool.GetCachedPreviewFrame(false, true, {});
    const auto processedWithTwo = tool.RunFrameAndReportProgress(1);
    EXPECT_TRUE(updated.has_value() && processedWithTwo.has_value());
    if (updated && processedWithTwo)
        EXPECT_TRUE(SamePixels(updated->bitmap, Converter::Convert(processedWithTwo->bitmap, PixelFormat::RGB48)));
    if (preview && updated)
        EXPECT_TRUE(!SamePixels(preview->bitmap, updated->bitmap));
END_TEST

BEGIN_TEST(RgbPreviewResizesAfterFlatCorrection)
    TestAppHost host;
    TestFiles files;
    auto reader = std::make_shared<ImageReaderWindow>();
    FlatFieldWindow tool;
    tool.SetInput(reader);
    const auto region = MainWindow::GetInstance().GetImageRegionAvail();
    const Size available{std::max(1, int(region.width)), std::max(1, int(region.height))};
    const auto width = uint32_t(available.width + 32);
    const auto lights = files.Save("lights.ser", {MakeFrame(PixelFormat::RGB48, 6000, 6500, width)});
    const auto flat = files.Save("flat.ser", {MakeFrame(PixelFormat::RGB48, 10000, 18000, width)});
    EXPECT_TRUE(SetFiles(*reader, {lights}, {0}, 1, 0));
    EXPECT_TRUE(SetFiles(tool, {flat}, {0}, 1, 0, 65.0f));
    const auto preview = tool.GetCachedPreviewFrame(true, false, {});
    ImageWriterWindow writer;
    writer.SetInput(reader);
    const auto writerPreview = writer.GetNativePreviewFrame(0, {});
    EXPECT_TRUE(writerPreview.has_value());
    EXPECT_EQ(size_t(0), writer.GetCompletedTaskCount());
    const auto processed = tool.RunFrameAndReportProgress(0);
    EXPECT_TRUE(preview.has_value() && processed.has_value());
    if (preview && processed)
    {
        const auto size = ResizeTransform::GetSizeWithPreservedRatio({int(width), 64}, available);
        EXPECT_TRUE(SamePixels(preview->bitmap, ResizeTransform::Resize(processed->bitmap, size)));
    }
END_TEST

BEGIN_TEST(RgbNormalizationDoesNotDependOnWhichSourceUsesTheFlatFirst)
    const auto flat = MakeFrame(PixelFormat::RGB48, 10000, 20000);
    auto first = MakeFrame(PixelFormat::RGB48, 6000, 6000);
    auto second = first->Clone();
    const auto camera = std::make_shared<CameraSettings>();
    camera->blackLevel = 1000;
    camera->channelPremultipiers = {1.5f, 1.25f, 1.0f, 1.0f};
    second->SetCameraSettings(camera);
    auto reference = second->Clone();
    reference->SetCameraSettings(camera);
    BitmapDivisor::Divide(first, {.pDivisor = flat});
    auto cached = BitmapDivisor::Divide(second, {.pDivisor = flat});
    auto fresh = BitmapDivisor::Divide(reference, {.pDivisor = flat->Clone()});
    EXPECT_TRUE(SamePixels(cached, fresh));
END_TEST

END_SUITE
ACMB_TESTS_NAMESPACE_END
