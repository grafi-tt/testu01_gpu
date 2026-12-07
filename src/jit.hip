// SPDX-License-Identifier: Apache-2.0
//
// The run-time compilation of the kernels: the device code (device.hpp) followed by the source of the generator (and
// the stateful functions of a counter-based one), compiled by hiprtc (or NVRTC) for the current device and loaded as a
// module (Generator::Impl of jit.hpp).
#include "jit.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace testu01_gpu {

namespace {

// the sources of device.hpp and testu01_gpu_params.hpp, embedded by the build as raw string literals
constexpr char kDeviceSource[] =
#include "device.inc"
    ;
constexpr char kParamsSource[] =
#include "params.inc"
    ;

// after the source: a counter-based generator (without TESTU01_GPU_STATEFUL) read as a stateful one, of the position
// as the state
constexpr char kCounterSource[] = R"(
#ifndef TESTU01_GPU_STATEFUL
__device__ inline void testu01_gpu_seek(const testu01_gpu::Params&, uint64_t pos, testu01_gpu::State& s) {
    s.w[0] = pos;
}
__device__ inline void testu01_gpu_next(const testu01_gpu::Params& p, testu01_gpu::State& s,
                                        uint32_t (&out)[testu01_gpu::kLanes]) {
    testu01_gpu_generate(p, s.w[0], out);
    s.w[0] += testu01_gpu::kLanes;
}
#endif
)";

#ifdef TESTU01_GPU_CUDA
// NVRTC: the program of the source (with the header testu01_gpu_params.hpp) compiled for the current device, as
// a CUBIN for its architecture if NVRTC supports it, else as the PTX of the newest architecture below it (which
// the driver compiles when loading it)
std::vector<char> compile_program(const std::string& src) {
    const auto rtc = [](nvrtcResult r, std::string_view what) {
        if (r != NVRTC_SUCCESS) throw std::runtime_error(std::format("{}: {}", what, nvrtcGetErrorString(r)));
    };
    int dev, major, minor;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    int narch = 0;
    rtc(nvrtcGetNumSupportedArchs(&narch), "nvrtcGetNumSupportedArchs");
    std::vector<int> archs(narch);
    rtc(nvrtcGetSupportedArchs(archs.data()), "nvrtcGetSupportedArchs");
    const int want = 10 * major + minor;
    int use = 0;
    for (const int a : archs)
        if (a <= want && a > use) use = a;
    if (!use)
        throw std::runtime_error(
            std::format("NVRTC supports no architecture up to the compute capability {}.{}", major, minor));
    const bool cubin = use == want;
    const std::string arch = std::format("--gpu-architecture={}{}", cubin ? "sm_" : "compute_", use);
    const char* opts[] = {arch.c_str(), "--std=c++17"};
    const char *headers[] = {kParamsSource}, *include_names[] = {"testu01_gpu_params.hpp"};
    nvrtcProgram prog;
    rtc(nvrtcCreateProgram(&prog, src.c_str(), "device.hpp", 1, headers, include_names), "nvrtcCreateProgram");
    const nvrtcResult r = nvrtcCompileProgram(prog, 2, opts);
    if (r != NVRTC_SUCCESS) {
        size_t n = 0;
        nvrtcGetProgramLogSize(prog, &n);
        std::string log(n, '\0');
        nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error(std::format("nvrtc: {}\n{}", nvrtcGetErrorString(r), log));
    }
    size_t size = 0;
    std::vector<char> code;
    if (cubin) {
        rtc(nvrtcGetCUBINSize(prog, &size), "nvrtcGetCUBINSize");
        code.resize(size);
        rtc(nvrtcGetCUBIN(prog, code.data()), "nvrtcGetCUBIN");
    } else {
        rtc(nvrtcGetPTXSize(prog, &size), "nvrtcGetPTXSize");
        code.resize(size);
        rtc(nvrtcGetPTX(prog, code.data()), "nvrtcGetPTX");
    }
    nvrtcDestroyProgram(&prog);
    return code;
}
#else
// hiprtc: the program of the source (with the header testu01_gpu_params.hpp) compiled for the current device
std::vector<char> compile_program(const std::string& src) {
    const auto rtc = [](hiprtcResult r, std::string_view what) {
        if (r != HIPRTC_SUCCESS) throw std::runtime_error(std::format("{}: {}", what, hiprtcGetErrorString(r)));
    };
    hipDevice_t dev;
    CK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, dev));
    const std::string arch = std::format("--offload-arch={}", std::string_view(prop.gcnArchName));
    const char* opts[] = {arch.c_str(), "-O3", "-std=c++17"};
    const char *headers[] = {kParamsSource}, *include_names[] = {"testu01_gpu_params.hpp"};
    hiprtcProgram prog;
    rtc(hiprtcCreateProgram(&prog, src.c_str(), "device.hpp", 1, headers, include_names), "hiprtcCreateProgram");
    const hiprtcResult r = hiprtcCompileProgram(prog, 3, opts);
    if (r != HIPRTC_SUCCESS) {
        size_t n = 0;
        hiprtcGetProgramLogSize(prog, &n);
        std::string log(n, '\0');
        hiprtcGetProgramLog(prog, log.data());
        hiprtcDestroyProgram(&prog);
        throw std::runtime_error(std::format("hiprtc: {}\n{}", hiprtcGetErrorString(r), log));
    }
    size_t size = 0;
    rtc(hiprtcGetCodeSize(prog, &size), "hiprtcGetCodeSize");
    std::vector<char> code(size);
    rtc(hiprtcGetCode(prog, code.data()), "hiprtcGetCode");
    hiprtcDestroyProgram(&prog);
    return code;
}
#endif

}  // namespace

Generator::Impl::Impl(const std::string& source, const std::string& name) {
    const std::string src =
        std::format("{}\n#line 1 \"{}\"\n{}\n#line 1 \"testu01_gpu_counter\"{}", std::string_view(kDeviceSource), name,
                    source, std::string_view(kCounterSource));
    const std::vector<char> code = compile_program(src);
#ifdef TESTU01_GPU_CUDA
    CK(cudaFree(nullptr));  // the primary context of the device, current for the driver API
    CK(cuModuleLoadData(&module_, code.data()));
#else
    CK(hipModuleLoadData(&module_, code.data()));
#endif
    for (auto [f, fname] : {std::pair{&poker, "ktest_poker"},
                            {&coupon, "ktest_coupon"},
                            {&gap, "ktest_gap"},
                            {&maxoft, "ktest_maxoft"},
                            {&permut, "ktest_permut"},
                            {&points, "kpoints"},
                            {&spacings, "kspacings"},
                            {&insert, "kinsert"},
                            {&fourier_bits, "kfourier_bits"},
                            {&fourier_acc, "kfourier_acc"},
                            {&cp_outputs, "kcp_outputs"},
                            {&cp_cells, "kcp_cells"},
                            {&cp_scatter, "kcp_scatter"},
                            {&cp_pairs, "kcp_pairs"},
                            {&krun, "krun"},
                            {&weight, "ktest_weight"},
                            {&savir2, "ktest_savir2"},
                            {&gcd, "ktest_gcd"},
                            {&serial, "kserial"},
                            {&perm_points, "kperm_points"},
                            {&cp_slab, "kcp_slab"},
                            {&hamming, "ktest_hamming"},
                            {&autocor, "kautocor"},
                            {&samplecorr, "ksamplecorr"},
                            {&bitrun, "kbitrun"},
                            {&longhead, "klonghead"},
                            {&uniform, "kuniform"},
                            {&strip, "ktest_strip"},
                            {&periods, "ktest_periods"},
                            {&walk, "kwalk"},
                            {&sumcoll, "ktest_sumcoll"},
                            {&matrank, "ktest_matrank"},
                            {&mat_fill, "kmat_fill"},
                            {&mat_rank, "kmat_rank"},
                            {&appear, "kappear"}})
#ifdef TESTU01_GPU_CUDA
        CK(cuModuleGetFunction(f, module_, fname));
#else
        CK(hipModuleGetFunction(f, module_, fname));
#endif
}

#ifdef TESTU01_GPU_CUDA
Generator::Impl::~Impl() {
    (void)cuModuleUnload(module_);
}
#else
Generator::Impl::~Impl() {
    (void)hipModuleUnload(module_);
}
#endif

Generator::Generator(const std::string& source, const std::string& name)
    : impl_(std::make_unique<Impl>(source, name)) {}
Generator::~Generator() = default;

}  // namespace testu01_gpu
