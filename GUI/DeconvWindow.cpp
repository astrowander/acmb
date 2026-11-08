#include "DeconvWindow.h"
#include "MainWindow.h"
#include "../Transforms/DeconvPSF.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"
#include "../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

namespace
{
    constexpr int settingsVersion = -0x44435635;
    constexpr int globalSettingsVersion = -0x44435634;
    constexpr int keyframedSettingsVersion = -0x44435633;
    constexpr int previousSettingsVersion = -0x44435632;
    struct PreCircularSettings
    {
        double threshold;
        int minStarSize, maxStarSize, iterations;
        double intensity;
        std::array<double, 3> background;
        double step;
        DeconvTransform::Settings Upgrade() const
        {
            return {threshold, minStarSize, maxStarSize, iterations, intensity, background, step, 1.0};
        }
    };
    struct LegacyDeconvSettings
    {
        double threshold;
        int minStarSize, maxStarSize, iterations;
        double intensity;
        std::array<double, 3> background;
        DeconvTransform::Settings Upgrade() const
        {
            return {threshold, minStarSize, maxStarSize, iterations, intensity, background, 0.001};
        }
    };
    // Previous raw settings layout; the saved memory cap is discarded.
    struct PreviousDeconvSettings
    {
        double threshold;
        int minStarSize, maxStarSize, iterations;
        double intensity;
        std::array<double, 3> background;
        double covarianceStep;
        int memoryLimitMB;
        DeconvTransform::Settings Upgrade() const
        {
            return {threshold, minStarSize, maxStarSize, iterations, intensity, background, covarianceStep};
        }
    };
}

DeconvWindow::DeconvWindow()
    : PipelineElementWindow("Deconvolution")
{
}

DeconvWindow::Settings DeconvWindow::GetCurrentSettings() const
{
    std::lock_guard lock(_settingsMutex);
    return _settings;
}

PixelFormat DeconvWindow::GetOutputPixelFormat(PixelFormat input) const
{
    return input == PixelFormat::Bayer16 ? PixelFormat::RGB48 : input;
}

void DeconvWindow::DrawPipelineElementControls()
{
    std::lock_guard lock(_settingsMutex);
    auto dragDouble = [&](const char* label, double& value, float speed, float min, float max, const char* help)
    {
        float displayed = float(value);
        if (UI::DragFloat(label, &displayed, speed, min, max, help, this))
            value = displayed;
    };
    dragDouble("Intensity", _settings._intensity, 0.01f, 0, 1, "Blend with the original image; use 1 for full shape correction");
    dragDouble("Target star sigma (px)", _settings._targetSigma, 0.05f, 0.1f, 20, "Desired circular star width in original pixels (FWHM = 2.355 x sigma). Automatically limited by the measured minor width to keep the correction valid; no final smoothing is applied");
    UI::DragInt("Iterations", &_settings._iterations, 1, 0, 100, "Restoration iterations; zero preserves the input", this);
    dragDouble("Star threshold (%)", _settings._thresholdPercents, 0.1f, 0, 100, "Detection threshold above the image median");
    UI::DragInt("Minimum star size", &_settings._minStarSize, 1, 1, _settings._maxStarSize, "Minimum detected star width and height in original pixels", this);
    UI::DragInt("Maximum star size", &_settings._maxStarSize, 1, _settings._minStarSize, 1000, "Maximum detected star width and height in original pixels", this);
    dragDouble("PSF tolerance (px^2)", _settings._psfCovarianceStep, 0.001f, 0.001f, 1,
        "Maximum variance/covariance difference for PSF reuse; higher values reduce processing time and memory");
    const auto memory = GetDeconvPSFReuseCacheStats();
    ImGui::TextWrapped("Last PSF field (all tools): %llu bytes", static_cast<unsigned long long>(memory.lastFieldBytes));
    ImGui::TextWrapped("Retained PSF cache: %llu bytes", static_cast<unsigned long long>(memory.bytes));
    UI::SetTooltipIfHovered("Process-wide PSF cache, including source snapshots. Fixed cap: 1,073,741,824 bytes (1 GiB). Solver buffers and concurrent active fields are separate.", MainWindow::cMenuScaling);
    if (memory.rejectedBytes > DeconvTransform::PSFMemoryLimitBytes)
    {
        ImGui::TextColored({1, 0.65f, 0.2f, 1}, "Warning: PSF cap exceeded");
        ImGui::TextWrapped("Requires at least %llu bytes; cap is 1,073,741,824 bytes. Increase PSF tolerance.", static_cast<unsigned long long>(memory.rejectedBytes));
    }
    int channels = 3;
    float maximum = 65535;
    if (auto input = GetInput())
        if (auto params = input->GetImageParams())
        {
            const auto format = GetOutputPixelFormat(params->GetPixelFormat());
            channels = ChannelCount(format);
            maximum = BytesPerChannel(format) == 1 ? 255.0f : 65535.0f;
        }
    const char* labels[]{channels == 1 ? "Background" : "Background R", "Background G", "Background B"};
    for (int c = 0; c < std::min(channels, 3); ++c)
        dragDouble(labels[c], _settings._background[c], 1, 0, maximum, "Fixed background in original channel units; zero disables the background term");
    ImGui::BeginDisabled(MainWindow::GetInstance().IsInterfaceLocked());
    if (ImGui::Button(_pickingBackground ? "Cancel background picker" : "Pick background from preview"))
        _pickingBackground = !_pickingBackground;
    ImGui::EndDisabled();
    UI::SetTooltipIfHovered("Click a background pixel in the preview to sample the original input values", MainWindow::cMenuScaling);
    if (_pickingBackground)
        ImGui::TextWrapped("Click the background in the preview. Escape or right-click cancels.");
}

Expected<void, std::string> DeconvWindow::PickBackground(float x, float y)
{
    if (!(x >= 0 && x < 1 && y >= 0 && y < 1))
        return unexpected("Background position is outside the preview");
    auto input = GetInputPreviewFrame(true, true, [] { return false; });
    if (!input) return unexpected(input.error());
    try
    {
        auto bitmap = input->bitmap;
        if (!bitmap) return unexpected("No input bitmap");
        if (bitmap->GetPixelFormat() == PixelFormat::Bayer16)
            bitmap = DebayerTransform::Debayer(bitmap, bitmap->GetCameraSettings());
        const auto px = std::min(uint32_t(x * bitmap->GetWidth()), bitmap->GetWidth() - 1);
        const auto py = std::min(uint32_t(y * bitmap->GetHeight()), bitmap->GetHeight() - 1);
        std::array<double, 3> background{};
        for (uint32_t c = 0; c < std::min<uint32_t>(3, ChannelCount(bitmap->GetPixelFormat())); ++c)
            background[c] = bitmap->GetChannel(px, py, c);
        std::lock_guard lock(_settingsMutex);
        _settings._background = background;
        return {};
    }
    catch (const std::exception& error) { return unexpected(error.what()); }
}

bool DeconvWindow::DrawPreviewInteraction(ImVec2 origin, ImVec2 size)
{
    if (!_pickingBackground || MainWindow::GetInstance().IsInterfaceLocked()) return false;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsMouseClicked(ImGuiMouseButton_Right))
    {
        _pickingBackground = false;
        return false;
    }
    if (size.x <= 0 || size.y <= 0) return false;
    ImGui::SetCursorScreenPos(origin);
    ImGui::InvisibleButton("##BackgroundPicker", size);
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    if (!ImGui::IsItemClicked()) return false;
    const auto mouse = ImGui::GetIO().MousePos;
    const auto result = PickBackground((mouse.x - origin.x) / size.x, (mouse.y - origin.y) / size.y);
    if (!result)
    {
        _showError = true;
        _error = result.error();
        return false;
    }
    _pickingBackground = false;
    return true;
}

PipelineFrame DeconvWindow::ApplySettings(PipelineFrame source, const Settings& settings)
{
    source.Validate();
    if (!source.bitmap)
        throw std::invalid_argument("Deconvolution input bitmap is null");
    if (source.bitmap->GetPixelFormat() == PixelFormat::Bayer16)
    {
        const auto camera = source.bitmap->GetCameraSettings();
        source = source.WithBitmap(DebayerTransform::Debayer(source.bitmap, camera));
    }
    return source.WithBitmap(DeconvTransform::ApplyTransform(source.bitmap, settings));
}

PipelineFrame DeconvWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t)
{
    return ApplySettings(source, GetCurrentSettings());
}

IBitmapPtr DeconvWindow::ProcessBitmapFromPrimaryInput(IBitmapPtr source, size_t frameIndex)
{
    return ProcessFrameFromPrimaryInput({source, nullptr}, frameIndex).bitmap;
}

Expected<PipelineFrame, std::string> DeconvWindow::GeneratePreviewFrame(bool, bool,
    std::function<bool()> isCanceled)
{
    if (isCanceled && isCanceled())
        return unexpected("Preview generation cancelled");
    // Always restore native-resolution input, including downstream preview requests.
    // Display resizing happens only after restoration in the preview publisher.
    auto input = GetInputPreviewFrame(true, true, isCanceled);
    if (!input) return unexpected(input.error());
    if (isCanceled && isCanceled())
        return unexpected("Preview generation cancelled");
    try
    {
        auto result = ApplySettings(*input, GetCurrentSettings());
        if (isCanceled && isCanceled())
            return unexpected("Preview generation cancelled");
        return result;
    }
    catch (const std::exception& error) { return unexpected(error.what()); }
}

void DeconvWindow::Serialize(std::ostream& out) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize(out);
    gui::Serialize(settingsVersion, out);
    gui::Serialize(_settings, out);
}

bool DeconvWindow::Deserialize(std::istream& in)
{
    std::lock_guard lock(_settingsMutex);
    if (!PipelineElementWindow::Deserialize(in) || _remainingBytes < int(sizeof(int))) return false;
    const int version = gui::Deserialize<int>(in, _remainingBytes);
    if (version == settingsVersion)
    {
        if (_remainingBytes < int(sizeof(Settings))) return false;
        _settings = gui::Deserialize<Settings>(in, _remainingBytes);
    }
    else if (version == globalSettingsVersion || version == keyframedSettingsVersion)
    {
        if (_remainingBytes < int(sizeof(PreCircularSettings))) return false;
        _settings = gui::Deserialize<PreCircularSettings>(in, _remainingBytes).Upgrade();
        if (version == keyframedSettingsVersion)
            gui::Deserialize<std::map<int, PreCircularSettings>>(in, _remainingBytes);
    }
    else if (version == previousSettingsVersion)
    {
        if (_remainingBytes < int(sizeof(PreviousDeconvSettings))) return false;
        _settings = gui::Deserialize<PreviousDeconvSettings>(in, _remainingBytes).Upgrade();
        gui::Deserialize<std::map<int, PreviousDeconvSettings>>(in, _remainingBytes);
    }
    else
    {
        in.seekg(-std::streamoff(sizeof(int)), std::ios_base::cur);
        _remainingBytes += sizeof(int);
        if (_remainingBytes < int(sizeof(LegacyDeconvSettings))) return false;
        _settings = gui::Deserialize<LegacyDeconvSettings>(in, _remainingBytes).Upgrade();
        gui::Deserialize<std::map<int, LegacyDeconvSettings>>(in, _remainingBytes);
    }
    if (!in) return false;
    try
    {
        DeconvTransform::Create(PixelFormat::Gray16, _settings);
    }
    catch (const std::invalid_argument&) { return false; }
    return true;
}

int DeconvWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize() + sizeof(settingsVersion) + gui::GetSerializedStringSize(_settings);
}

REGISTER_TOOLS_ITEM(DeconvWindow);
ACMB_GUI_NAMESPACE_END
