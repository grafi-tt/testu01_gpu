// SPDX-License-Identifier: Apache-2.0
//
// The run-time compilation of the kernels for a generator (Generator::Impl, defined in jit.hip), and what the host
// code needs to use them: the checks of the errors of the GPU runtime (CK) and the launches of the kernels.
#ifndef TESTU01_GPU_JIT_HPP_
#define TESTU01_GPU_JIT_HPP_

#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

#include "device.hpp"
#include "gpu.hpp"
#include "testu01_gpu.hpp"

namespace testu01_gpu {

#ifdef TESTU01_GPU_CUDA
inline constexpr std::string_view kBackend = "CUDA";
#else
inline constexpr std::string_view kBackend = "HIP";
#endif

inline void check(gpuError_t e, std::string_view what, const char* file, int line) {
    if (e != gpuSuccess)
        throw std::runtime_error(std::format("{} {} at {}:{} ({})", kBackend, gpuGetErrorString(e), file, line, what));
}
#ifdef TESTU01_GPU_CUDA
// the errors of the driver API (the modules and the launches)
inline void check(CUresult e, std::string_view what, const char* file, int line) {
    if (e == CUDA_SUCCESS) return;
    const char* s = nullptr;
    if (cuGetErrorString(e, &s) != CUDA_SUCCESS || !s) s = "unknown error";
    throw std::runtime_error(std::format("CUDA {} at {}:{} ({})", s, file, line, what));
}
#endif
#define CK(x) ::testu01_gpu::check((x), #x, __FILE__, __LINE__)

// The kernels of device.hpp for a generator, compiled at run time by hiprtc (or NVRTC) with the source of the
// generator after the device code, so that the generator is inlined as straight-line code (which is
// several times faster than interpreting a generator on GPU), and loaded as a module.
struct Generator::Impl {
    Impl(const std::string& source, const std::string& name);
    ~Impl();
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    // the kernel of a test
    gpuFunction_t of(const detail::Poker&) const { return poker; }
    gpuFunction_t of(const detail::Coupon&) const { return coupon; }
    gpuFunction_t of(const detail::Gap&) const { return gap; }
    gpuFunction_t of(const detail::MaxOft&) const { return maxoft; }
    gpuFunction_t of(const detail::Permut&) const { return permut; }
    gpuFunction_t of(const detail::Weight&) const { return weight; }
    gpuFunction_t of(const detail::Savir2&) const { return savir2; }
    gpuFunction_t of(const detail::Gcd&) const { return gcd; }
    gpuFunction_t of(const detail::Hamming&) const { return hamming; }
    gpuFunction_t of(const detail::Strip&) const { return strip; }
    gpuFunction_t of(const detail::Periods&) const { return periods; }
    gpuFunction_t of(const detail::SumColl&) const { return sumcoll; }
    gpuFunction_t of(const detail::MatRank&) const { return matrank; }

    gpuFunction_t poker, coupon, gap, maxoft, permut, points, spacings, insert, fourier_bits, fourier_acc, cp_outputs,
        cp_cells, cp_scatter, cp_pairs, cp_slab, krun, weight, savir2, gcd, serial, perm_points, hamming, autocor,
        samplecorr, bitrun, longhead, uniform, strip, periods, walk, sumcoll, matrank, mat_fill, mat_rank, appear;

private:
    gpuModule_t module_ = nullptr;
};

// launch the kernel f on grid blocks of block threads with shmem bytes of dynamic LDS (shared memory)
template <class... A>
void launch(gpuFunction_t f, unsigned grid, unsigned block, unsigned shmem, A... a) {
    void* args[] = {static_cast<void*>(&a)...};
#ifdef TESTU01_GPU_CUDA
    CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, shmem, nullptr, args, nullptr));
#else
    CK(hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, shmem, nullptr, args, nullptr));
#endif
}

}  // namespace testu01_gpu

#endif
