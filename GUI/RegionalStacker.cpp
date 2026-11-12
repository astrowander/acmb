#include "RegionalStacker.h"
#include "RegionalProcessing.h"
#include "../Registrator/BaseStacker.h"
#include "../Registrator/registrator.h"
#include "../Registrator/StackEngineConstants.h"
#include "../Transforms/DebayerTransform.h"
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <cmath>

namespace acmb::gui
{
namespace
{
std::vector<std::vector<Star>> DetectStackerStars(const PipelineFrame& frame, double threshold,
    uint32_t minStarSize, uint32_t maxStarSize, bool ground, std::optional<Rect> area = std::nullopt)
{
    Registrator registrator(threshold,minStarSize,maxStarSize);
    if (area)
        registrator.Registrate(frame.bitmap, *area);
    else
        registrator.Registrate(frame.bitmap);
    auto stars=registrator.GetStars();
    if(frame.skyMask) {
        for(auto& tile:stars) {
            std::erase_if(tile,[&](const Star& star) {
                const int x=std::clamp(int(std::lround(star.center.x)),0,int(frame.bitmap->GetWidth())-1);
                const int y=std::clamp(int(std::lround(star.center.y)),0,int(frame.bitmap->GetHeight())-1);
                const auto sky=frame.skyMask->GetChannel(x,y,0);
                return ground ? sky>=32768 : sky<32768;
            });
        }
    }
    return stars;
}

class RegionAccumulator : public BaseStacker
{
    bool _ground;
    RegionMask _mask;
    IBitmapPtr _reference;
    std::vector<float> _values, _weights, _variances;
    std::vector<uint32_t> _counts;
    std::unique_ptr<FastAligner> _simpleAligner;
    std::function<bool()> _isCanceled;
    bool _hasReference = false;

    double Coverage(int x,int y) const {
        const double sky = _mask->GetChannel(x,y,0)/65535.0;
        return _ground ? 1-sky : sky;
    }
    std::vector<std::vector<Star>> DetectStars(IBitmapPtr bitmap) {
        auto stars=DetectStackerStars({bitmap,_mask},_threshold,_minStarSize,_maxStarSize,_ground);
        size_t count=0;
        for(const auto& tile:stars) count+=tile.size();
        if(count<3) throw std::runtime_error(std::string("Not enough stars to align the ")+(_ground?"ground":"sky")+
            ". Choose Light (w/o alignment) for that region.");
        return stars;
    }
    PointD MapGrid(PointD p) const {
        const auto& cell=_grid[(size_t(p.y)/cGridPixelSize)*_gridWidth+size_t(p.x)/cGridPixelSize];
        if(cell.empty()) return {-1,-1};
        const TriangleTransformPair* chosen=nullptr;
        double distance=std::numeric_limits<double>::max();
        for(const auto& pair:cell) {
            if(pair.first.IsPointInside(p)) { chosen=&pair; break; }
            const double d=p.Distance(pair.first.GetCenter());
            if(d<distance) { chosen=&pair; distance=d; }
        }
        if(!chosen || chosen->second==agg::trans_affine_null()) return {-1,-1};
        chosen->second.transform(&p.x,&p.y);
        return p;
    }
    void Accumulate(IBitmapPtr bitmap,const std::function<PointD(PointD)>& map) {
        const uint32_t channels=ChannelCount(_pixelFormat);
        tbb::parallel_for(tbb::blocked_range<uint32_t>(0,_height),[&](const auto& rows) {
            for(auto y=rows.begin();y<rows.end();++y) {
                if(_isCanceled && _isCanceled()) throw std::runtime_error("Stacking canceled");
                for(uint32_t x=0;x<_width;++x) {
                    const auto p=map({double(x),double(y)});
                    if(!std::isfinite(p.x)||!std::isfinite(p.y)||p.x<0||p.y<0||p.x>_width-1||p.y>_height-1) continue;
                    const int left=int(p.x),top=int(p.y),right=std::min(left+1,int(_width)-1),bottom=std::min(top+1,int(_height)-1);
                    const double dx=p.x-left,dy=p.y-top;
                    const std::array<int,4> xs{left,right,left,right},ys{top,top,bottom,bottom};
                    const std::array<double,4> spatial{(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy};
                    std::array<double,4> weights{};
                    double coverage=0;
                    for(int i=0;i<4;++i) { weights[i]=spatial[i]*Coverage(xs[i],ys[i]); coverage+=weights[i]; }
                    if(coverage<=0.000001) continue;
                    for(uint32_t c=0;c<channels;++c) {
                        double sample=0;
                        for(int i=0;i<4;++i) sample+=weights[i]*bitmap->GetChannel(xs[i],ys[i],c);
                        sample/=coverage; // Premultiplied sampling avoids horizon contamination.
                        const size_t index=(size_t(y)*_width+x)*channels+c;
                        auto& value=_values[index]; auto& weight=_weights[index]; auto& variance=_variances[index];
                        if(_stackMode==StackMode::StarTrails) { value=float(weight>0?std::max(double(value),sample):sample); weight+=float(coverage); continue; }
                        const double delta=sample-value;
                        if(_counts[index]>5 && std::abs(delta)>3*std::sqrt(std::max(0.0f,variance))) continue;
                        const double sum=weight+coverage;
                        value+=float(delta*coverage/sum);
                        variance=float((weight*variance+coverage*delta*(sample-value))/sum);
                        weight=float(sum); ++_counts[index];
                    }
                }
            }
        });
    }
public:
    RegionAccumulator(const ImageParams& params,RegionalStackSettings settings,bool ground,
        const std::function<bool()>& isCanceled)
        :BaseStacker(params,settings.mode),_ground(ground),_isCanceled(isCanceled) {
        _threshold=settings.threshold;
        _minStarSize=settings.minStarSize;
        _maxStarSize=settings.maxStarSize;
        const size_t size=size_t(_width)*_height*ChannelCount(_pixelFormat);
        _values.resize(size); _weights.resize(size); _variances.resize(size); _counts.resize(size);
    }
    void AddFrame(const PipelineFrame& frame) {
        frame.Validate();
        if(!frame.skyMask) throw std::invalid_argument("Every regional stacking frame must have a sky/ground mask");
        ValidateFrameParams(*frame.bitmap);
        _mask=frame.skyMask;
        const auto identity=[](PointD p){return p;};
        if(!_hasReference) {
            _reference=frame.bitmap;
            _pCameraSettings=frame.bitmap->GetCameraSettings();
            _hasReference=true;
            // Empty regions need no alignment reference.
            bool present=false;
            for(uint32_t y=0;y<_height && !present;++y)
                for(uint32_t x=0;x<_width;++x) if(Coverage(x,y)>0) {present=true;break;}
            if(present && (_stackMode==StackMode::Light || _stackMode==StackMode::Simple)) {
                const auto stars=DetectStars(frame.bitmap);
                if(_stackMode==StackMode::Light)
                    for(const auto& tile:stars) _aligners.push_back(std::make_shared<FastAligner>(tile));
                else {
                    std::vector<Star> flat;
                    for(const auto& tile:stars) flat.insert(flat.end(),tile.begin(),tile.end());
                    _simpleAligner=std::make_unique<FastAligner>(flat);
                }
            }
            Accumulate(frame.bitmap,identity);
            return;
        }
        if(_stackMode==StackMode::Light && !_aligners.empty()) {
            const auto stars=DetectStars(frame.bitmap);
            // Validate matches before the triangulator accesses its input.
            size_t matches=0;
            for(size_t i=0;i<_aligners.size();++i) { _aligners[i]->Align(stars[i]); matches+=_aligners[i]->GetMatches().size(); }
            if(matches<3) throw std::runtime_error("Cannot align regional stack: fewer than three matching stars");
            CalculateAligningGrid(stars);
            Accumulate(frame.bitmap,[&](PointD p){return MapGrid(p);});
        } else if(_stackMode==StackMode::Simple && _simpleAligner) {
            std::vector<Star> flat;
            for(const auto& tile:DetectStars(frame.bitmap)) flat.insert(flat.end(),tile.begin(),tile.end());
            _simpleAligner->Align(flat,true);
            if(_simpleAligner->GetMatches().size()<3) throw std::runtime_error("Cannot align regional stack: fewer than three matching stars");
            auto inverse=_simpleAligner->GetTransform();
            inverse.invert();
            Accumulate(frame.bitmap,[&](PointD p){inverse.transform(&p.x,&p.y);return p;});
        } else Accumulate(frame.bitmap,identity);
    }
    void CallAddBitmapHelper(IBitmapPtr bitmap) override { Accumulate(bitmap,[](PointD p){return p;}); }
    void CallAddBitmapWithAlignmentHelper(IBitmapPtr bitmap) override { Accumulate(bitmap,[&](PointD p){return MapGrid(p);}); }
    IBitmapPtr CallGeneratingResultHelper() override {
        auto output=_reference->Clone();
        const uint32_t channels=ChannelCount(_pixelFormat);
        const double maximum=BytesPerChannel(_pixelFormat)==1?255:65535;
        for(uint32_t y=0;y<_height;++y)
            for(uint32_t x=0;x<_width;++x)
                for(uint32_t c=0;c<channels;++c) {
                    const size_t index=(size_t(y)*_width+x)*channels+c;
                    if(_weights[index]>0) output->SetChannel(x,y,c,uint32_t(std::lround(std::clamp(double(_values[index]),0.0,maximum))));
                }
        return output;
    }
};
}

std::vector<Star> FindStackerStars(const PipelineFrame& frame, const RegionalStackSettings& settings, bool ground,
    std::optional<Rect> area)
{
    frame.Validate();
    std::vector<Star> stars;
    for(const auto& tile:DetectStackerStars(frame,settings.threshold,settings.minStarSize,settings.maxStarSize,ground,area))
        stars.insert(stars.end(), tile.begin(), tile.end());
    return stars;
}

PipelineFrame StackRegionalFrames(size_t count,const std::function<PipelineFrame(size_t)>& readFrame,
    RegionalStackSettings sky,RegionalStackSettings ground,const std::function<bool()>& isCanceled,
    const std::function<void(float)>& progress)
{
    if(!count) throw std::invalid_argument("No frames to stack");
    auto first=readFrame(0);
    first.Validate();
    if(!first.skyMask) throw std::invalid_argument("Regional stacking requires a sky/ground mask");
    const bool debayer=first.bitmap->GetPixelFormat()==PixelFormat::Bayer16 &&
        (sky.mode!=StackMode::DarkOrFlat || ground.mode!=StackMode::DarkOrFlat);
    const auto prepare=[&](PipelineFrame frame) {
        if(debayer && frame.bitmap->GetPixelFormat()==PixelFormat::Bayer16) {
            const auto camera=frame.bitmap->GetCameraSettings();
            frame.bitmap=DebayerTransform::Debayer(frame.bitmap,camera);
            frame.bitmap->SetCameraSettings(camera);
        }
        return frame;
    };
    first=prepare(first);
    // A single frame needs neither star detection nor interpolation.
    if(count==1) return first;
    RegionAccumulator skyStack(*first.bitmap,sky,false,isCanceled),groundStack(*first.bitmap,ground,true,isCanceled);
    for(size_t i=0;i<count;++i) {
        if(isCanceled && isCanceled()) throw std::runtime_error("Stacking canceled");
        auto frame=i?prepare(readFrame(i)):first;
        skyStack.AddFrame(frame); groundStack.AddFrame(frame);
        if(progress) progress(float(i+1)/float(count+1));
    }
    auto output=BlendRegionalResults(skyStack.GetResult(),groundStack.GetResult(),first.skyMask);
    return {output,first.skyMask};
}
}
