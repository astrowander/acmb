#include "../../Transforms/DeconvTransform.h"
#include "../../Transforms/DeconvPSF.h"
#include <tbb/global_control.h>
#include "../../Transforms/CropTransform.h"
#include "DeconvProfile.h"
#define NOMINMAX
#include <Windows.h>
#include <psapi.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <string>
#include <fstream>
using namespace acmb;
static double CPUTime(){FILETIME a,b,c,d;GetProcessTimes(GetCurrentProcess(),&a,&b,&c,&d);ULARGE_INTEGER u{},k{};u.LowPart=d.dwLowDateTime;u.HighPart=d.dwHighDateTime;k.LowPart=c.dwLowDateTime;k.HighPart=c.dwHighDateTime;return double(u.QuadPart+k.QuadPart)/10000;}
int main(int argc,char** argv){try {
 const std::string kind=argc>1?argv[1]:"single";
 int w=argc>2?std::stoi(argv[2]):512,h=argc>3?std::stoi(argv[3]):384;
 const bool rgb=argc>4 && std::string(argv[4])=="rgb";
 const int iterations=argc>5?std::stoi(argv[5]):8;
 const int repetitions=argc>6?std::stoi(argv[6]):3;
 const bool cold=argc>7 && std::string(argv[7])=="cold";
 const double step=argc>8?std::stod(argv[8]):psfCacheCovarianceStep;
 const int budget=argc>9?std::stoi(argv[9]):256;
 const int threads=argc>10?std::stoi(argv[10]):0;
 std::unique_ptr<tbb::global_control> threadLimit;
 if(threads>0)threadLimit=std::make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism,threads);
 IBitmapPtr image;
 if(kind=="real" || kind=="info") {
  image=IBitmap::Create("G:/Projects/AstroCombine/Tests/TestFiles/TIFF/m22.tif");
  std::cout<<"IMAGE,"<<image->GetWidth()<<","<<image->GetHeight()<<","<<int(image->GetPixelFormat())<<std::endl;
  if(kind=="info")return 0;
  if(w>0 && h>0)image=CropTransform::Crop(image,{0,0,std::min(w,int(image->GetWidth())),std::min(h,int(image->GetHeight()))});
 } else {
  image=IBitmap::Create(w,h,rgb?PixelFormat::RGB48:PixelFormat::Gray16);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){
   double value=1000;
   const int stars=(kind=="single"||kind=="wide")?1:4;
   for(int i=0;i<stars;++i){
    const double cx=stars==1?w*.5:((i%2)?w*.8:w*.2);
    const double cy=stars==1?h*.5:((i/2)?h*.8:h*.2);
    const double sigma=kind=="wide"?3.0:(kind=="varying"?1.3+.3*i:1.5);
    const double angle=kind=="elliptic"?.15+.25*i:0;
    const double dx=x-cx,dy=y-cy,u=dx*std::cos(angle)+dy*std::sin(angle),v=-dx*std::sin(angle)+dy*std::cos(angle);
    const double major=kind=="elliptic"?(2.2+.15*i):sigma;
    value+=10000*std::exp(-.5*(u*u/(major*major)+v*v/(sigma*sigma)));
   }
   for(uint32_t c=0;c<ChannelCount(image->GetPixelFormat());++c)image->SetChannel(x,y,c,uint32_t(value+.5));
  }
 }
 DeconvTransform::Settings settings;settings._iterations=iterations;settings._background={1000,1000,1000};settings._maxStarSize=40;settings._psfCovarianceStep=step;settings._psfMemoryLimitMB=budget;
 std::cout<<std::fixed<<std::setprecision(6);
 // One untimed warm-up. Subsequent runs rebuild preparation exactly as production ApplyTransform does.
 for(int run=(argc>12 && std::string(argv[12])=="nowarm"?0:-1);run<repetitions;++run){
  if(cold)ClearDeconvPSFReuseCache();
  deconv_profile::Reset();const double cpuStart=CPUTime();const auto start=std::chrono::steady_clock::now();
  auto result=DeconvTransform::ApplyTransform(image,settings);
  const double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),cpu=CPUTime()-cpuStart;
  if(!result)throw std::runtime_error("null result");
  std::cout<<"RUN,"<<kind<<","<<image->GetWidth()<<","<<image->GetHeight()<<","<<ChannelCount(image->GetPixelFormat())<<","<<iterations<<","<<run<<","<<wall<<","<<cpu<<std::endl;
  uint64_t checksum=1469598103934665603ull;
  for(uint32_t y=0;y<result->GetHeight();y+=std::max(1u,result->GetHeight()/32))
   for(uint32_t x=0;x<result->GetWidth();x+=std::max(1u,result->GetWidth()/32))
    for(uint32_t c=0;c<ChannelCount(result->GetPixelFormat());++c)checksum=(checksum^result->GetChannel(x,y,c))*1099511628211ull;
  std::cout<<"CHECKSUM,"<<run<<","<<checksum<<std::endl;
  if(argc>11 && run==repetitions-1) {
   std::ofstream dump(argv[11],std::ios::binary);
   dump.write(result->GetPlanarScanline(0),result->GetByteSize());
  }
  const auto reuse=GetDeconvPSFReuseCacheStats();
  std::cout<<"REUSE,"<<run<<","<<reuse.hits<<","<<reuse.builds<<","<<reuse.bytes<<","<<reuse.limit<<","<<reuse.entries<<","<<reuse.kernels<<std::endl;
  if(run>=0){
   for(int p=0;p<deconv_profile::Count;++p)std::cout<<"PHASE,"<<run<<","<<deconv_profile::names[p]<<","<<deconv_profile::entries[p].ms.load()<<","<<deconv_profile::entries[p].calls.load()<<std::endl;
   PROCESS_MEMORY_COUNTERS memory{};GetProcessMemoryInfo(GetCurrentProcess(),&memory,sizeof(memory));
   std::cout<<"CACHE,"<<run<<","<<deconv_profile::uniqueKernels<<","<<deconv_profile::maxKernel<<","<<(deconv_profile::pixelsWithPSF?deconv_profile::kernelAreaSum/deconv_profile::pixelsWithPSF:0)<<","<<memory.PeakWorkingSetSize<<","<<deconv_profile::detectedStars<<","<<deconv_profile::retainedStars<<std::endl;
  }
 }
 return 0;
}catch(const std::exception& e){std::cerr<<"ERROR,"<<e.what()<<std::endl;return 1;}}
