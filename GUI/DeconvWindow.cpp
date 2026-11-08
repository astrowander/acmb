#include "DeconvWindow.h"
#include "MainWindow.h"
#include "Serializer.h"
#include "ImGuiHelpers.h"
#include "../Transforms/DebayerTransform.h"

ACMB_GUI_NAMESPACE_BEGIN

namespace
{
    constexpr int settingsVersion = -0x44435632;
    struct LegacyDeconvSettings
    {
        double threshold;
        int minStarSize, maxStarSize, iterations;
        double intensity;
        std::array<double, 3> background;
        DeconvTransform::Settings Upgrade() const
        {
            return {threshold, minStarSize, maxStarSize, iterations, intensity, background, 0.001, 256};
        }
    };
}

DeconvWindow::DeconvWindow()
    : PipelineElementWindow("Deconvolution")
    , SettingsInterpolationUser<DeconvTransform>(this, Settings{})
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
    dragDouble("Intensity", _settings._intensity, 0.01f, 0, 1, "Blend between the original image and restored detail");
    UI::DragInt("Iterations", &_settings._iterations, 1, 0, 100, "Restoration iterations; zero preserves the input", this);
    dragDouble("Star threshold (%)", _settings._thresholdPercents, 0.1f, 0, 100, "Detection threshold above the image median");
    UI::DragInt("Minimum star size", &_settings._minStarSize, 1, 1, _settings._maxStarSize, "Minimum detected star width and height in original pixels", this);
    UI::DragInt("Maximum star size", &_settings._maxStarSize, 1, _settings._minStarSize, 1000, "Maximum detected star width and height in original pixels", this);
    dragDouble("PSF tolerance (px^2)", _settings._psfCovarianceStep, 0.001f, 0.001f, 1,
        "Maximum variance/covariance difference for PSF reuse; higher values reduce processing time and memory");
    UI::DragInt("PSF cache (MiB)", &_settings._psfMemoryLimitMB, 16, 1, 4096,
        "Memory limit for a prepared PSF field and retained fields reused between adjustments", this);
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

PipelineFrame DeconvWindow::ProcessFrameFromPrimaryInput(PipelineFrame source, size_t frameIndex)
{
    return ApplySettings(source, GetInterpolatedSettings(int(frameIndex)));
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

void DeconvWindow::OnPreviewedFrameNumberChanged(int value)
{
    PipelineElementWindow::OnPreviewedFrameNumberChanged(value);
    const auto settings = GetInterpolatedSettings(GetPreviewedFrameNumber());
    std::lock_guard lock(_settingsMutex);
    _settings = settings;
}

void DeconvWindow::OnKeyframeCommited()
{
    InsertOrAssignSettings(GetPreviewedFrameNumber(), GetCurrentSettings());
}

void DeconvWindow::Serialize(std::ostream& out) const
{
    std::lock_guard lock(_settingsMutex);
    PipelineElementWindow::Serialize(out);
    gui::Serialize(settingsVersion, out);
    gui::Serialize(_settings, out);
    SettingsInterpolationUser<DeconvTransform>::Serialize(out);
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
        SettingsInterpolationUser<DeconvTransform>::Deserialize(in, _remainingBytes);
    }
    else
    {
        in.seekg(-std::streamoff(sizeof(int)), std::ios_base::cur);
        _remainingBytes += sizeof(int);
        if (_remainingBytes < int(sizeof(LegacyDeconvSettings))) return false;
        _settings = gui::Deserialize<LegacyDeconvSettings>(in, _remainingBytes).Upgrade();
        const auto track = gui::Deserialize<std::map<int, LegacyDeconvSettings>>(in, _remainingBytes);
        for (const auto& [frame, settings] : track)
            InsertOrAssignSettings(frame, settings.Upgrade());
    }
    if (!in) return false;
    try
    {
        DeconvTransform::Create(PixelFormat::Gray16, _settings);
        for (int frame : GetKeyframeNumbers())
            DeconvTransform::Create(PixelFormat::Gray16, GetInterpolatedSettings(frame));
    }
    catch (const std::invalid_argument&) { return false; }
    return true;
}

int DeconvWindow::GetSerializedStringSize() const
{
    std::lock_guard lock(_settingsMutex);
    return PipelineElementWindow::GetSerializedStringSize() + sizeof(settingsVersion) + gui::GetSerializedStringSize(_settings)
        + SettingsInterpolationUser<DeconvTransform>::GetSerializedStringSize();
}

REGISTER_TOOLS_ITEM(DeconvWindow);
ACMB_GUI_NAMESPACE_END
