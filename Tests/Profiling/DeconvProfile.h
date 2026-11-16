#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <atomic>
namespace deconv_profile {
enum Phase { Total, Stars, Triangulation, Rasterization, Cache, Kernel, Fit, Solver, Forward, Transpose, Ratio, Update, InputConversion, OutputConversion, CacheStats, Preparation, Normalization, SolverSetup, Blend, Clone, GrayConversion, ReuseLookup, ReuseStore, Count };
inline const char* names[]{"total", "stars", "triangulation", "rasterization", "psf_cache", "kernel_generation", "moment_fit", "solver", "forward_H", "transpose_HT", "ratio", "update", "input_conversion", "output_conversion", "cache_stats", "preparation", "normalization_HT", "solver_setup", "final_blend", "source_clone", "gray_conversion", "reuse_lookup", "reuse_store"};
struct Entry { std::atomic<double> ms{0}; std::atomic<uint64_t> calls{0}; };
inline std::array<Entry, Count> entries;
inline uint64_t uniqueKernels=0, maxKernel=0, pixelsWithPSF=0, detectedStars=0, retainedStars=0;
inline double kernelAreaSum=0;
struct Scope {
 Phase phase; std::chrono::steady_clock::time_point start; bool active=true;
 explicit Scope(Phase value):phase(value),start(std::chrono::steady_clock::now()){}
 void Stop(){if(!active)return;active=false;auto& e=entries[phase];e.ms.fetch_add(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),std::memory_order_relaxed);e.calls.fetch_add(1,std::memory_order_relaxed);}
 ~Scope(){Stop();}
};
// Reset only between completed transforms; metadata is sampled by the calling thread.
inline void Reset(){for(auto& e:entries){e.ms.store(0,std::memory_order_relaxed);e.calls.store(0,std::memory_order_relaxed);}uniqueKernels=maxKernel=pixelsWithPSF=detectedStars=retainedStars=0;kernelAreaSum=0;}
}
