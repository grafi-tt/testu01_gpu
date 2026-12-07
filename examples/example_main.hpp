// SPDX-License-Identifier: Apache-2.0
//
// The command line of the examples: example [seed] [scale] [tests] [fast] [battery] runs the tests of testu01_gpu on
// a generator of the seed. tests "all" runs all of them, or the comma-separated names of some, of the battery small,
// crush or big (default, BigCrush); or @file the instances of a file, one per line as the results show them (e.g.
// "poker n=400000 r=24 d=64 k=64"; scale and battery are then ignored).
#pragma once

#ifdef TESTU01_GPU_CUDA
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif

#include <charconv>
#include <cstdint>
#include <exception>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#include "testu01_gpu.hpp"

namespace example {

// a number of the command line, all of it (an integer in hexadecimal with 0x)
template <typename T> T number(std::string_view a) {
    int base = 10;
    if constexpr (std::is_integral_v<T>) {
        if (a.starts_with("0x") || a.starts_with("0X")) a.remove_prefix(2), base = 16;
    }
    T v{};
    const auto [end, ec] = [&] {
        if constexpr (std::is_integral_v<T>) return std::from_chars(a.data(), a.data() + a.size(), v, base);
        else return std::from_chars(a.data(), a.data() + a.size(), v);
    }();
    if (ec != std::errc() || end != a.data() + a.size()) throw std::invalid_argument(std::format("not a number: {}", a));
    return v;
}

// Run the tests of the command line on the generator of source (named name) with the parameters of the seed, after
// check(gen, params) if set (throwing for a generator not as expected). The exit status of main.
inline int main(int argc, char **argv, const char *source, const char *name,
                const std::function<testu01_gpu::Params(uint64_t seed)> &params_of,
                const std::function<void(const testu01_gpu::Generator &, const testu01_gpu::Params &)> &check = {}) {
    try {
        const std::vector<std::string_view> args(argv + 1, argv + argc);
        const uint64_t seed = args.size() > 0 ? number<uint64_t>(args[0]) : 1;
        const double scale = args.size() > 1 ? number<double>(args[1]) : 1;
        testu01_gpu::Options o;
        if (args.size() > 3) o.fast = number<int>(args[3]) != 0;
        testu01_gpu::Suite suite = testu01_gpu::Suite::kBigCrush;
        if (args.size() > 4) {
            const std::string_view b = args[4];
            if (b == "small") suite = testu01_gpu::Suite::kSmallCrush;
            else if (b == "crush") suite = testu01_gpu::Suite::kCrush;
            else if (b != "big") throw std::invalid_argument(std::format("battery: small, crush or big, not {}", b));
        }
        // the instances of the battery, of the tests named
        std::vector<testu01_gpu::TestParams> tests = testu01_gpu::suite_tests(suite, scale);
        if (args.size() > 2 && args[2].starts_with("@")) {
            std::ifstream in{std::string(args[2].substr(1))};
            if (!in) throw std::invalid_argument(std::format("cannot read {}", args[2].substr(1)));
            tests = testu01_gpu::parse_tests(std::string(std::istreambuf_iterator<char>(in), {}));
        } else if (args.size() > 2 && args[2] != "all") {
            tests = testu01_gpu::select_tests(tests, args[2]);
        }
        o.report = [](const testu01_gpu::Result &r) {
            std::cout << testu01_gpu::format(r) << std::endl;
        };
        // wait for the device by blocking the thread, instead of spinning on a CPU core
#ifdef TESTU01_GPU_CUDA
        if (cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) != cudaSuccess) std::cerr << "warning: cudaSetDeviceFlags failed\n";
#else
        if (hipSetDeviceFlags(hipDeviceScheduleBlockingSync) != hipSuccess) std::cerr << "warning: hipSetDeviceFlags failed\n";
#endif
        const testu01_gpu::Generator gen(source, name);
        const testu01_gpu::Params params = params_of(seed);
        if (check) check(gen, params);
        testu01_gpu::Battery battery;
        const testu01_gpu::Summary s = battery.run(gen, params, tests, o);
        std::cout << std::format("summary\tmin_p={:.3g}\tmax_p={:.6g}\tflagged={}\n", s.min_p, s.max_p, s.flagged);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << std::format("error: {}\n", e.what());
        return 1;
    }
}

}  // namespace example
