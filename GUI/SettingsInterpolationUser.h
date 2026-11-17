#pragma once
#include "ImGuiHelpers.h"
#include "PipelineElementWindow.h"
#include "Serializer.h"
#include <vector>
#include <mutex>

ACMB_GUI_NAMESPACE_BEGIN

class ISettingsInterpolationUser
{
public:
    virtual ~ISettingsInterpolationUser() = default;
    virtual void DrawFrameCounter(float availableWidth) = 0;
    virtual void CutExtraKeyframes(int maxFrame) = 0;
    virtual std::vector<int> GetKeyframeNumbers() const = 0;
    virtual bool AssignSettingsToPreviousKeyframe(bool onlyIfEdited = false) = 0;
};

template<typename TransformType>
class SettingsInterpolationUser : public ISettingsInterpolationUser
{
public:
    using Transform = TransformType;
    using Settings = typename TransformType::Settings;

    std::vector<int> GetKeyframeNumbers() const override
    {
        std::lock_guard lock(_trackMutex);
        std::vector<int> frames;
        frames.reserve(ActiveSettings().size());
        for (const auto& entry : ActiveSettings())
            frames.push_back(entry.first);
        return frames;
    }

private:
    std::map<int, Settings> _mSettings;
    std::map<int, Settings> _groundSettings;
    mutable std::recursive_mutex _trackMutex;
    auto& ActiveSettings() { return IsGroundSettingsActive() ? _groundSettings : _mSettings; }
    const auto& ActiveSettings() const { return IsGroundSettingsActive() ? _groundSettings : _mSettings; }
    PipelineElementWindow* _pHostWindow = nullptr;

protected:
    virtual Settings GetCurrentSettings() const = 0;
    virtual bool IsGroundSettingsActive() const { return false; }
    void InitializeGroundKeyframes() { std::lock_guard lock(_trackMutex); _groundSettings = _mSettings; }
    void InsertOrAssignGroundSettings(int index, const Settings& settings)
    { std::lock_guard lock(_trackMutex); _groundSettings[index] = settings; }
    Settings GetGroundInterpolatedSettings(int frameIndex) const
    { std::lock_guard lock(_trackMutex); return InterpolateSettings(_groundSettings, frameIndex); }
    void SerializeGroundKeyframes(std::ostream& out) const
    { std::lock_guard lock(_trackMutex); gui::Serialize(_groundSettings, out); }
    void DeserializeGroundKeyframes(std::istream& in, int& remainingBytes)
    { std::lock_guard lock(_trackMutex); _groundSettings = gui::Deserialize<std::map<int, Settings>>(in, remainingBytes); }
    int GetGroundKeyframesSerializedSize() const
    { std::lock_guard lock(_trackMutex); return gui::GetSerializedStringSize(_groundSettings); }

    SettingsInterpolationUser(PipelineElementWindow* pHostWindow, Settings defaultSettings)
    : _pHostWindow( pHostWindow ) 
    {
        _mSettings[0] = defaultSettings;
        _groundSettings[0] = defaultSettings;
    }

    std::pair<int,Settings> GetKeyFrameForFrame(int frameIndex) const
    {
        std::lock_guard lock(_trackMutex);
        auto it = _mSettings.upper_bound(frameIndex);
        if ( it == _mSettings.end() )
        {
            return *std::prev(it);
        }

        if ( it == _mSettings.begin() )
            return *it;

        return *std::prev(it);
    }

    void InsertOrAssignSettings(int index, const Settings& settings)
    {
        std::lock_guard lock(_trackMutex);
        _mSettings[index] = settings;
    }

    void ReplaceKeyframes(std::map<int, Settings> settings)
    {
        std::lock_guard lock(_trackMutex);
        _mSettings = std::move(settings);
    }

    static Settings InterpolateSettings(const std::map<int, Settings>& track, int frameIndex)
    {
        if (track.empty()) return Settings{};
        auto next = track.upper_bound(frameIndex);
        if (next == track.end()) return std::prev(next)->second;
        if (next == track.begin()) return next->second;
        auto previous = std::prev(next);
        return TransformType::Interpolate(previous->second, next->second,
            double(frameIndex - previous->first) / double(next->first - previous->first));
    }

    Settings GetInterpolatedSettings(int frameIndex) const
    { std::lock_guard lock(_trackMutex); return InterpolateSettings(_mSettings, frameIndex); }

public:
    bool AssignSettingsToPreviousKeyframe(bool onlyIfEdited = false) override
    {
        const int frame = _pHostWindow->GetPreviewedFrameNumber();
        if (frame < 0)
            return false;
        const auto settings = GetCurrentSettings();
        std::lock_guard lock(_trackMutex);
        auto& track = ActiveSettings();
        if (onlyIfEdited && settings == InterpolateSettings(track, frame))
            return false;
        if (frame == 0 && onlyIfEdited)
        {
            track[0] = settings;
            return true;
        }
        const auto next = track.lower_bound(frame);
        if (next == track.begin())
            return false;
        std::prev(next)->second = settings;
        return true;
    }

protected:
    void DrawFrameCounter(float availableWidth) override
    {
        std::lock_guard lock(_trackMutex);
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float buttonWidth = std::max(1.0f, (availableWidth - spacing) * 0.5f);

        int currentFrame = _pHostWindow->GetPreviewedFrameNumber();
        auto it = ActiveSettings().find(currentFrame);
        if ( it != ActiveSettings().end() )
        {
            UI::Button("Commit", { buttonWidth, 0 }, [&]
            {
                _pHostWindow->OnKeyframeCommited();
            }, "Commit this keyframe", nullptr);
            
            // Can't delete the first keyframe
            if ( currentFrame != 0 )
            {
                ImGui::SameLine();

                UI::Button("Delete", { buttonWidth, 0 }, [&]
                {
                    ActiveSettings().erase(it);
                    _pHostWindow->OnPreviewedFrameNumberChanged(currentFrame);
                }, "Delete this keyframe", nullptr);
            }
        }
        else
        {
            UI::Button("Add", { availableWidth, 0 }, [&]
            {
                _pHostWindow->OnKeyframeCommited();
            }, "Add this keyframe", nullptr );
        }

        UI::Button("< Prev", { buttonWidth, 0 },
                   [&]
        {
            auto it = ActiveSettings().lower_bound(currentFrame);
            if ( it != ActiveSettings().begin() )
                --it;

            currentFrame = it->first;
            _pHostWindow->OnPreviewedFrameNumberChanged(currentFrame);
        }, "Go to previous keyframe", nullptr);

        ImGui::SameLine();

        UI::Button("Next >", { buttonWidth, 0 },
                   [&]
        {
            auto it = ActiveSettings().upper_bound(currentFrame);
            if ( it != ActiveSettings().end() )
            {
                currentFrame = it->first;
                _pHostWindow->OnPreviewedFrameNumberChanged(currentFrame);
            }
        }, "Go to next keyframe", nullptr);

        ImGui::BeginDisabled(ActiveSettings().lower_bound(currentFrame) == ActiveSettings().begin());
        UI::Button("Assign settings to\nprev keyframe", { availableWidth, 0 }, [&]
        {
            AssignSettingsToPreviousKeyframe();
        }, "Assign current settings to the previous keyframe", _pHostWindow);
        ImGui::EndDisabled();
    }

    void Serialize(std::ostream& out) const
    {
        std::lock_guard lock(_trackMutex);
        gui::Serialize(_mSettings, out);
    }

    void Deserialize(std::istream& in, int& remainingBytes)
    {
        std::lock_guard lock(_trackMutex);
        _mSettings = gui::Deserialize<std::map<int, Settings>>(in, remainingBytes);
    }

    int GetSerializedStringSize() const
    {
        std::lock_guard lock(_trackMutex);
        return
            gui::GetSerializedStringSize(_mSettings);
    }

    void CutExtraKeyframes(int maxFrame) override
    {
        std::lock_guard lock(_trackMutex);
        _mSettings.erase(_mSettings.upper_bound(maxFrame), _mSettings.end());
        _groundSettings.erase(_groundSettings.upper_bound(maxFrame), _groundSettings.end());
    }

};

ACMB_GUI_NAMESPACE_END
