// SPDX-License-Identifier: Apache-2.0
//
// testu01_gpu: the tests of TestU01 on a GPU by HIP (ROCm) or CUDA, with the instances of its batteries SmallCrush,
// Crush and BigCrush, for a counter-based generator (a generator computing the output at any position of its sequence)
// or a stateful one that can jump to any position. See README.md.
//
// Usage:
//
//   testu01_gpu::Generator gen(source);   // compiles the kernels with the generator, by hiprtc or NVRTC
//   testu01_gpu::Params params{};          // the key, etc., as the source reads them
//   testu01_gpu::Battery battery;          // the device memory, reused across the runs
//   testu01_gpu::Options o;
//   o.report = [](const testu01_gpu::Result &r) { std::cout << testu01_gpu::format(r) << std::endl; };
//   const auto tests = testu01_gpu::suite_tests(testu01_gpu::Suite::kBigCrush);  // the instances of the tests
//   const testu01_gpu::Summary s = battery.run(gen, params, tests, o);
//
// The source of a counter-based generator defines, in the global namespace,
//
//   __device__ inline void testu01_gpu_generate(const testu01_gpu::Params &p, uint64_t pos,
//                                               uint32_t (&out)[testu01_gpu::kLanes])
//
// writing the 32-bit outputs at the positions pos, pos + 1, ..., pos + kLanes - 1 of the sequence. That of a stateful
// generator defines the macro TESTU01_GPU_STATEFUL and
//
//   __device__ inline void testu01_gpu_seek(const testu01_gpu::Params &p, uint64_t pos, testu01_gpu::State &s)
//   __device__ inline void testu01_gpu_next(const testu01_gpu::Params &p, testu01_gpu::State &s,
//                                           uint32_t (&out)[testu01_gpu::kLanes])
//
// seek sets the state s (kStateWords 64-bit words, as the source likes) to the position pos (a jump from the start of
// the sequence of p), and next writes the outputs at the kLanes positions from that of s and moves s past them. Every
// thread of a kernel seeks once, to the start of its share of consecutive positions, and calls next from there (most
// kernels run 2^18 threads, so a share is about n / 2^18 outputs of a test of n outputs). The source
// is compiled after the device code of the library, so it is inlined into the kernels; hiprtc and NVRTC have no
// standard headers, but uint32_t, uint64_t, UINT32_C and UINT64_C are available. outputs() reads the sequence as the
// kernels do, to check a generator against a reference implementation.
#pragma once

#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "testu01_gpu_params.hpp"
#include "testu01_gpu_tests.hpp"

namespace testu01_gpu {

// A generator: the kernels of the tests compiled with its source by hiprtc (or NVRTC) for the current device,
// and loaded as a module. Compiling takes a few seconds; the kernels are reused across runs.
class Generator {
public:
    // the source (see above); name is that of the program in the messages of hiprtc or NVRTC
    explicit Generator(const std::string& source, const std::string& name = "generator");
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;
    struct Impl;
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// the kinds of statistics, and so of the lines of format()
enum class Stat {
    kChiSquare,        // stat: chi-square, df: its degrees of freedom
    kPoisson,          // stat: the number of collisions, mean: its mean
    kNormal,           // stat: a standard normal z
    kAndersonDarling,  // stat: A^2
    kClosePairs,       // stat: a statistic of ClosePairs (NP, mNP, ... in statistic)
    kDiscrete,         // stat: an integer of a discrete distribution (e.g. the longest run of LongestHeadRun)
};

// a statistic of a test
struct Result {
    std::string test;       // the name of the test (e.g. "poker", "collision", as in kAllTests)
    std::string params;     // the parameters of the instance (e.g. "n=400000000 r=0 d=8 k=8", as to_string)
    std::string statistic;  // the statistic, for a test of several (e.g. "AD" of MaxOft, "mNP2S" of ClosePairs)
    Stat kind;
    double stat = 0, mean = 0;
    long df = 0;
    double p = 0;        // the p-value (of the right tail, as TestU01)
    double z = 0;        // its z-score for the summary (0 if none)
    double seconds = 0;  // the time of the test
};

// the line of a result, as TestU01 prints it in spirit: the instance (as to_string, so that it can be given back to
// parse_test), the statistic and its p-value, marked with ***** outside [0.001, 0.999]
std::string format(const Result& r);

// the smallest and the largest p-values, the largest z-score, and the number of p-values outside
// [0.001, 0.999]
struct Summary {
    double min_p = 1, max_p = 0, max_z = 0;
    int flagged = 0;
    void add(double p, double z = 0) {
        min_p = p < min_p ? p : min_p;
        max_p = p > max_p ? p : max_p;
        max_z = z > max_z ? z : max_z;
        flagged += p < 0.001 || p > 0.999;
    }
    void add(const Summary& o) {
        min_p = o.min_p < min_p ? o.min_p : min_p;
        max_p = o.max_p > max_p ? o.max_p : max_p;
        max_z = o.max_z > max_z ? o.max_z : max_z;
        flagged += o.flagged;
    }
};

struct Options {
    // the instances run by Battery::run without a list of them: select_tests(suite_tests(suite, scale), tests)
    Suite suite = Suite::kBigCrush;  // the battery
    std::string tests = kAllTests;   // the tests to run (comma-separated names of kAllTests; those of the battery run)
    double scale = 1;                // multiplies the sample sizes of the battery (see suite_tests)

    uint64_t first = 0;               // the first position of the sequence used by the tests
    double limit = HUGE_VAL;          // stop the tests once a z-score is above it (for searches)
    size_t memory = size_t(2) << 30;  // the device memory of the large tests (bytes): beyond it, they make their
                                      // points again by parts (the results are the same)
    bool fast = false;  // faster computations whose results differ from those of TestU01 by the order of the
                        // floating-point sums: the Anderson-Darling statistics of SampleProd and SampleMean summed
                        // on GPU (by a parallel reduction) instead of in order on the host
    std::function<void(const Result&)> report;  // called for every statistic (if set)
};

// A test failing completely, e.g. a generator so bad that the observations of a test take far more
// outputs than expected; the errors of HIP or CUDA are std::runtime_error.
struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The device memory of the tests, allocated when a test needs it and kept across runs.
class Battery {
public:
    Battery();
    ~Battery();
    Battery(const Battery&) = delete;
    Battery& operator=(const Battery&) = delete;
    // Run the instances of the tests, in their order, on the sequence of the generator and the parameters. Every
    // test (and replication) takes the next range of consecutive positions from o.first, as TestU01 takes the
    // outputs of a single stream. The instances are checked by validate before any of them runs.
    Summary run(const Generator& gen, const Params& params, const std::vector<TestParams>& tests, const Options& o);
    // Run the instances of o.suite, o.tests and o.scale.
    Summary run(const Generator& gen, const Params& params, const Options& o);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The count outputs of the sequence of the generator from the position first, read as the kernels read them: every
// thread takes a share of them, seeking to its first position. For checking a generator against a reference
// implementation (e.g. the seek of a stateful generator, at the positions where the shares start).
std::vector<uint32_t> outputs(const Generator& gen, const Params& params, uint64_t first, size_t count);

}  // namespace testu01_gpu
