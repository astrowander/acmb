#include "RegionalProcessing.h"
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <cmath>

namespace acmb::gui
{
IBitmapPtr BlendRegionalResults(IBitmapPtr sky, IBitmapPtr ground, RegionMask mask)
{
    if (!sky || !ground || !mask || sky->GetPixelFormat() != ground->GetPixelFormat() ||
        sky->GetWidth() != ground->GetWidth() || sky->GetHeight() != ground->GetHeight())
        throw std::invalid_argument("Regional results must have matching image parameters");
    PipelineFrame{sky, mask}.Validate();
    auto output = IBitmap::Create(sky->GetWidth(), sky->GetHeight(), sky->GetPixelFormat());
    output->SetCameraSettings(sky->GetCameraSettings());
    const auto channels = ChannelCount(sky->GetPixelFormat());
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sky->GetHeight()), [&](const auto& rows) {
        for (auto y = rows.begin(); y < rows.end(); ++y)
            for (uint32_t x = 0; x < sky->GetWidth(); ++x) {
                const uint64_t weight = mask->GetChannel(x,y,0);
                for (uint32_t c = 0; c < channels; ++c)
                    output->SetChannel(x,y,c, uint32_t((weight * sky->GetChannel(x,y,c) +
                        (65535 - weight) * ground->GetChannel(x,y,c) + 32767) / 65535));
            }
    });
    return output;
}

// Sliding weighted histogram excludes the other region from the neighborhood.
// A coarse level keeps the 16-bit median search bounded to 512 bins.
struct WeightedHistogram
{
    std::vector<double> fine;
    std::array<double,256> coarse{};
    double total = 0;
    explicit WeightedHistogram(uint32_t bins) : fine(bins) {}
    void Add(uint32_t value, double weight) {
        fine[value] += weight; coarse[value >> 8] += weight; total += weight;
    }
    uint32_t Median(uint32_t fallback) const {
        if (total <= 0.000001) return fallback;
        double sum = 0, target = total * 0.5;
        for (uint32_t h = 0; h < 256; ++h) {
            if (sum + coarse[h] > target) {
                for (uint32_t v = h * 256; v < std::min<uint32_t>((h+1)*256, uint32_t(fine.size())); ++v) {
                    sum += fine[v];
                    if (sum > target) return v;
                }
            }
            sum += coarse[h];
        }
        return fallback;
    }
};

IBitmapPtr MedianBlurRegion(IBitmapPtr image, RegionMask mask, int radius, bool ground)
{
    PipelineFrame{image,mask}.Validate();
    if (!mask || radius < 0) throw std::invalid_argument("Invalid regional median parameters");
    if (!radius) return image->Clone();
    const auto width = int(image->GetWidth()), height = int(image->GetHeight());
    const auto channels = ChannelCount(image->GetPixelFormat());
    const auto bins = BytesPerChannel(image->GetPixelFormat()) == 1 ? 256u : 65536u;
    auto output = IBitmap::Create(width,height,image->GetPixelFormat());
    output->SetCameraSettings(image->GetCameraSettings());
    tbb::parallel_for(tbb::blocked_range<int>(0,height), [&](const auto& rows) {
        for (int y = rows.begin(); y < rows.end(); ++y) {
            std::vector<WeightedHistogram> histograms;
            for (uint32_t c=0; c<channels; ++c) histograms.emplace_back(bins);
            const int top = std::max(0,y-radius), bottom = std::min(height-1,y+radius);
            const auto addColumn = [&](int x, int sign) {
                if (x < 0 || x >= width) return;
                for (int row=top; row<=bottom; ++row) {
                    const double sky = mask->GetChannel(x,row,0) / 65535.0;
                    const double weight = sign * (ground ? 1-sky : sky);
                    for (uint32_t c=0; c<channels; ++c) histograms[c].Add(image->GetChannel(x,row,c),weight);
                }
            };
            for (int x=0; x<=std::min(width-1,radius); ++x) addColumn(x,1);
            for (int x=0; x<width; ++x) {
                if (x) { addColumn(x-radius-1,-1); addColumn(x+radius,1); }
                for (uint32_t c=0; c<channels; ++c)
                    output->SetChannel(x,y,c,histograms[c].Median(image->GetChannel(x,y,c)));
            }
        }
    });
    return output;
}

LevelsTransform::Settings AutoLevelsForRegion(IBitmapPtr image, RegionMask mask, bool ground, bool adjustChannels)
{
    PipelineFrame{image,mask}.Validate();
    if (!mask) return LevelsTransform::GetAutoSettings(image,adjustChannels);
    const auto channels = ChannelCount(image->GetPixelFormat());
    if (channels != 1 && channels != 3) throw std::invalid_argument("Unsupported auto-levels image format");
    const uint32_t bins = BytesPerChannel(image->GetPixelFormat()) == 1 ? 256 : 65536;
    std::vector<std::vector<double>> histograms(channels,std::vector<double>(bins));
    double total=0;
    for (uint32_t y=0; y<image->GetHeight(); ++y)
        for (uint32_t x=0; x<image->GetWidth(); ++x) {
            const double sky = mask->GetChannel(x,y,0)/65535.0;
            const double weight = ground ? 1-sky : sky;
            total += weight;
            for (uint32_t c=0; c<channels; ++c) histograms[c][image->GetChannel(x,y,c)] += weight;
        }
    if (total <= 0) throw std::runtime_error("The selected region contains no pixels");
    std::array<float,3> mins{},maxs{},medians{};
    const float maximum = float(bins-1);
    for (uint32_t c=0; c<channels; ++c) {
        uint32_t lo=0,hi=bins-1,median=0;
        while (lo<hi && histograms[c][lo]==0) ++lo;
        while (hi>lo && histograms[c][hi]==0) --hi;
        double count=0;
        for (uint32_t v=lo; v<=hi; ++v) { count+=histograms[c][v]; if(count>=total/2) { median=v; break; } }
        mins[c]=lo/maximum; maxs[c]=hi/maximum; medians[c]=median/maximum;
    }
    const auto gamma = [](float median,float lo,float hi) {
        if (hi<=lo || median<=lo || median>=hi) return 1.0f;
        return std::clamp(float(std::log((median-lo)/(hi-lo))/-2.14),0.1f,10.0f);
    };
    LevelsTransform::Settings result{.adjustChannels=adjustChannels};
    const int green = channels==3 ? 1 : 0;
    const float lo = channels==3 ? std::min({mins[0],mins[1],mins[2]}) : mins[0];
    const float hi = channels==3 ? std::max({maxs[0],maxs[1],maxs[2]}) : maxs[0];
    if (hi<=lo) return result; // Constant regions retain neutral settings.
    result.levels[0]={lo,gamma(medians[green],mins[green],maxs[green]),hi};
    if (channels==3 && adjustChannels) {
        for(int c=0;c<3;++c) {
            result.levels[c+1].min=(mins[c]-lo)/(hi-lo);
            result.levels[c+1].max=(maxs[c]-lo)/(hi-lo);
            result.levels[c+1].gamma=std::clamp(gamma(medians[c],mins[c],maxs[c])/result.levels[0].gamma,0.1f,10.0f);
            if (mins[c]==maxs[c]) result.levels[c+1]={};
        }
    }
    return result;
}
}
