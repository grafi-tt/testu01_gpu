// SPDX-License-Identifier: Apache-2.0
//
// The device memory of the tests and the computations on it: the counters of the launches, the histograms of the
// tests as state machines, the collisions and the sorted parts of the keys of the tests on points (by parts beyond
// the memory budget), ClosePairs and the FFTs of Fourier3.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "jit.hpp"

namespace testu01_gpu {

using detail::CpGrid;
using detail::HashTable;
using detail::kThreads;
using detail::Sink;
using detail::Tuples;

constexpr int kBlocks = 1024;       // blocks per launch
constexpr int kMaxLdsBins = 12288;  // histograms up to this size are accumulated in LDS first

using Kernels = Generator::Impl;

// The device memory of the tests on keys (the points of CollisionOver, BirthdaySpacings, CollisionPermut,
// SampleProd and SampleMean): two arrays of cap keys and a counter.
struct KeyBuffers {
    unsigned long long *a = nullptr, *b = nullptr, *count = nullptr;
    long long cap = 0;
    void ensure(long long n) {
        if (n <= cap) return;
        release();
        CK(gpuMalloc(reinterpret_cast<void**>(&a), sizeof(unsigned long long) * n));
        CK(gpuMalloc(reinterpret_cast<void**>(&b), sizeof(unsigned long long) * n));
        CK(gpuMalloc(reinterpret_cast<void**>(&count), sizeof(unsigned long long)));
        cap = n;
    }
    void release() {
        for (void* p : {static_cast<void*>(a), static_cast<void*>(b), static_cast<void*>(count)}) (void)gpuFree(p);
        a = b = count = nullptr;
        cap = 0;
    }
    KeyBuffers() = default;
    KeyBuffers(const KeyBuffers&) = delete;
    KeyBuffers& operator=(const KeyBuffers&) = delete;
    ~KeyBuffers() { release(); }
    long long read_count() const {
        unsigned long long c;
        CK(gpuMemcpy(&c, count, sizeof c, gpuMemcpyDeviceToHost));
        return static_cast<long long>(c);
    }
};

// The counters of the launches: every launch takes the next range of nthreads * stride consecutive
// counters from 0, and its threads take consecutive pieces of stride counters of it. So a test (or a
// replication) uses a single stream as in TestU01, and the counters stay far below 2^64 (about 2^40
// for all the tests).
class Counters {
public:
    static constexpr uint64_t kThreadsPerLaunch = static_cast<uint64_t>(kBlocks) * kThreads;
    // The stride covering the values of the observations of a thread: the largest share of n, of
    // values of mean and variance var per observation, with a margin of 12 standard deviations (and
    // for the overlap of the first observation), rounded up to the generation by kLanes. For a share of
    // fewer than 100 observations, whose sum is far from normal for heavy tails (e.g. the geometric
    // lengths of Gap), 40 standard deviations of an observation more; the stride costs nothing beyond the
    // values used, so the margin is generous.
    static uint64_t stride(long long n, double mean, double var, int extra = 0) {
        const double q = static_cast<double>((n + kThreadsPerLaunch - 1) / kThreadsPerLaunch);
        const double need = q * mean + 12 * std::sqrt(q * var) + (q < 100 ? 40 * std::sqrt(var) : 0) + extra;
        return (static_cast<uint64_t>(std::ceil(need)) + kLanes - 1) / kLanes * kLanes;
    }
    explicit Counters(uint64_t first = 0) : next_(first) {}
    // the base of the next launch with the stride
    uint64_t take(uint64_t stride) {
        const uint64_t b = next_;
        next_ += stride * kThreadsPerLaunch;
        return b;
    }

private:
    uint64_t next_;
};

// The real FFTs of Fourier3 by rocFFT or cuFFT (in double): batch sequences of n doubles in a, transformed to
// n / 2 + 1 complex coefficients each in f (unnormalized, as the FFT of TestU01), with the sums of their squares
// in b.
#ifdef TESTU01_GPU_CUDA
struct Fft {
    int n;
    long long batch;
    double *a = nullptr, *f = nullptr;
    double* b = nullptr;
    cufftHandle plan = 0;
    bool have_plan = false;
    Fft(int n_, long long batch_) : n(n_), batch(batch_) {
        CK(gpuMalloc(reinterpret_cast<void**>(&a), sizeof(double) * n * batch));
        CK(gpuMalloc(reinterpret_cast<void**>(&f), sizeof(double) * 2 * (n / 2 + 1) * batch));
        CK(gpuMalloc(reinterpret_cast<void**>(&b), sizeof(double) * (n / 4 + 1)));
        // the sequences and the coefficients contiguous, as the default layout of rocFFT
        int len[1] = {n};
        cf(cufftPlanMany(&plan, 1, len, nullptr, 1, n, nullptr, 1, n / 2 + 1, CUFFT_D2Z, static_cast<int>(batch)),
           "cufftPlanMany");
        have_plan = true;
    }
    ~Fft() {
        if (have_plan) cufftDestroy(plan);
        for (void* p : {static_cast<void*>(a), static_cast<void*>(f), static_cast<void*>(b)}) (void)gpuFree(p);
    }
    Fft(const Fft&) = delete;
    Fft& operator=(const Fft&) = delete;
    // transform the batch (on the null stream, after the kernels filling a)
    void execute() { cf(cufftExecD2Z(plan, a, reinterpret_cast<cufftDoubleComplex*>(f)), "cufftExecD2Z"); }
    static void cf(cufftResult st, std::string_view what) {
        if (st != CUFFT_SUCCESS)
            throw std::runtime_error(std::format("{}: cufft status {}", what, static_cast<int>(st)));
    }
};
#else
struct Fft {
    int n;
    long long batch;
    double *a = nullptr, *f = nullptr;
    double* b = nullptr;
    void* work = nullptr;
    rocfft_plan plan = nullptr;
    rocfft_execution_info info = nullptr;
    Fft(int n_, long long batch_) : n(n_), batch(batch_) {
        static std::once_flag setup;
        std::call_once(setup, [] { rf(rocfft_setup(), "rocfft_setup"); });
        CK(gpuMalloc(reinterpret_cast<void**>(&a), sizeof(double) * n * batch));
        CK(gpuMalloc(reinterpret_cast<void**>(&f), sizeof(double) * 2 * (n / 2 + 1) * batch));
        CK(gpuMalloc(reinterpret_cast<void**>(&b), sizeof(double) * (n / 4 + 1)));
        const size_t len[1] = {static_cast<size_t>(n)};
        rf(rocfft_plan_create(&plan, rocfft_placement_notinplace, rocfft_transform_type_real_forward,
                              rocfft_precision_double, 1, len, batch, nullptr),
           "rocfft_plan_create");
        rf(rocfft_execution_info_create(&info), "rocfft_execution_info_create");
        size_t ws = 0;
        rf(rocfft_plan_get_work_buffer_size(plan, &ws), "rocfft_plan_get_work_buffer_size");
        if (ws) {
            CK(gpuMalloc(&work, ws));
            rf(rocfft_execution_info_set_work_buffer(info, work, ws), "rocfft_execution_info_set_work_buffer");
        }
    }
    ~Fft() {
        if (info) rocfft_execution_info_destroy(info);
        if (plan) rocfft_plan_destroy(plan);
        for (void* p : {static_cast<void*>(a), static_cast<void*>(f), static_cast<void*>(b), work}) (void)gpuFree(p);
    }
    Fft(const Fft&) = delete;
    Fft& operator=(const Fft&) = delete;
    // transform the batch (on the null stream, after the kernels filling a)
    void execute() {
        void *in[1] = {a}, *out[1] = {f};
        rf(rocfft_execute(plan, in, out, info), "rocfft_execute");
    }
    static void rf(rocfft_status st, std::string_view what) {
        if (st != rocfft_status_success)
            throw std::runtime_error(std::format("{}: rocfft status {}", what, static_cast<int>(st)));
    }
};
#endif

// The device memory of a hash table of up to kTableSlots slots (64 MB), which fits in the cache of the GPU
// (the 128 MB Infinity Cache of RX 6800); more keys are inserted in several passes (see HashTable), as the
// random accesses to a table in the memory are slow.
struct HashBuffers {
    static constexpr uint64_t kTableSlots = UINT64_C(1) << 23;
    static constexpr double kMaxLoad = 0.5;  // the largest number of keys per slot in a pass
    unsigned long long *slots = nullptr, *counters = nullptr;
    uint64_t size = 0;  // the slots (a power of 2)
    HashBuffers() = default;
    HashBuffers(const HashBuffers&) = delete;
    HashBuffers& operator=(const HashBuffers&) = delete;
    ~HashBuffers() {
        (void)gpuFree(slots);
        (void)gpuFree(counters);
    }
    // the slots for n keys (a table of a pass for at most kMaxLoad keys per slot), and the bits of the passes
    int prepare(long long n) {
        uint64_t want = 1;
        while (static_cast<double>(want) * kMaxLoad < n && want < kTableSlots) want <<= 1;
        if (want > size) {
            (void)gpuFree(slots);
            CK(gpuMalloc(reinterpret_cast<void**>(&slots), sizeof(unsigned long long) * want));
            if (!counters) CK(gpuMalloc(reinterpret_cast<void**>(&counters), sizeof(unsigned long long) * 2));
            size = want;
        }
        int pb = 0;
        while (static_cast<double>(n >> pb) > kMaxLoad * size) ++pb;
        return pb;
    }
    // the empty table of the pass part of 2^pbits; the collisions are counted from the first pass
    HashTable table(int pbits, uint64_t part) {
        CK(gpuMemset(slots, 0xff, sizeof(unsigned long long) * size));
        if (part == 0) CK(gpuMemset(counters, 0, sizeof(unsigned long long) * 2));
        return {slots, counters, counters + 1, size - 1, pbits, part};
    }
    // the collisions in the table over the passes: the counted ones and those of the key kEmpty
    long long collisions() {
        unsigned long long c[2];
        CK(gpuMemcpy(c, counters, sizeof c, gpuMemcpyDeviceToHost));
        return static_cast<long long>(c[0] + (c[1] > 1 ? c[1] - 1 : 0));
    }
};

// The device memory of ClosePairs for up to ncoords coordinates (of points of at least 2 coordinates).
struct CpBuffers {
    static constexpr uint32_t kMaxCells = UINT32_C(1) << 22;
    static constexpr unsigned kCap = 50000;  // the distances kept (NUM_JUMPS_LIM of TestU01)
    static constexpr size_t kFixed =
        (sizeof(unsigned) + 2 * sizeof(unsigned long long)) * kMaxCells;  // the memory of the cells
    long long ncoords;
    uint32_t *pts = nullptr, *sorted = nullptr, *cell = nullptr, *dist = nullptr;
    unsigned *count = nullptr, *ndist = nullptr;
    unsigned long long *start = nullptr, *cursor = nullptr, *nslab = nullptr;
    explicit CpBuffers(long long ncoords_) : ncoords(ncoords_) {
        CK(gpuMalloc(reinterpret_cast<void**>(&pts), sizeof(uint32_t) * ncoords));
        CK(gpuMalloc(reinterpret_cast<void**>(&sorted), sizeof(uint32_t) * ncoords));
        CK(gpuMalloc(reinterpret_cast<void**>(&cell), sizeof(uint32_t) * (ncoords / 2 + 1)));
        CK(gpuMalloc(reinterpret_cast<void**>(&dist), sizeof(uint32_t) * kCap));
        CK(gpuMalloc(reinterpret_cast<void**>(&count), sizeof(unsigned) * kMaxCells));
        CK(gpuMalloc(reinterpret_cast<void**>(&ndist), sizeof(unsigned)));
        CK(gpuMalloc(reinterpret_cast<void**>(&start), sizeof(unsigned long long) * kMaxCells));
        CK(gpuMalloc(reinterpret_cast<void**>(&cursor), sizeof(unsigned long long) * kMaxCells));
        CK(gpuMalloc(reinterpret_cast<void**>(&nslab), sizeof(unsigned long long)));
    }
    ~CpBuffers() {
        for (void* p : {static_cast<void*>(pts), static_cast<void*>(sorted), static_cast<void*>(cell),
                        static_cast<void*>(dist), static_cast<void*>(count), static_cast<void*>(ndist),
                        static_cast<void*>(start), static_cast<void*>(cursor), static_cast<void*>(nslab)})
            (void)gpuFree(p);
    }
    CpBuffers(const CpBuffers&) = delete;
    CpBuffers& operator=(const CpBuffers&) = delete;
    // the coordinates for the budget (10 bytes per coordinate, the cells aside), or those of the need if less
    static long long coords_for(size_t budget, long long need) {
        const long long fit =
            static_cast<long long>((budget > kFixed + (size_t(64) << 20) ? budget - kFixed : size_t(64) << 20) / 10);
        return std::min(fit, need);
    }
};

// The device memory of the tests within the budget (bytes): the keys, ClosePairs and the FFTs.
struct Mem {
    size_t budget = size_t(2) << 30;
    KeyBuffers keys;
    HashBuffers hash;
    std::unique_ptr<CpBuffers> cp;
    std::unique_ptr<Fft> fft;
    // the keys of a pass: two arrays and the temporary memory of the sort
    long long key_cap() const { return std::max<long long>(static_cast<long long>(budget / 24), 1 << 20); }
};

// a launch of a kernel putting its keys into the sink
using Launch = std::function<void(const Sink&)>;

// The number of the keys equal to an earlier one among the n keys of f (the collisions), by the hash table:
// the keys stored once if they fit in the memory (for keys costly to make, as those of CollisionPermut),
// else by the parts of their hashes (equal keys have equal hashes), the keys being made again for every
// part. Either way the count is the same.
long long count_equal(const Kernels& kn, Mem& m, long long n, const Launch& f);

using PartFn = std::function<void(unsigned long long*, long long)>;

// The n keys of kbits bits of f, sorted, in increasing parts part_fn(keys, count) (the keys in m.keys.a):
// all at once if they fit in the memory, else by the parts of their top bits, the keys being made again
// for every part.
void sorted_parts(const Kernels& kn, Mem& m, long long n, int kbits, const Launch& f, const PartFn& part_fn);

// CollisionOver (and sknuth_Collision, with non-overlapping points): the number of collisions of n overlapping
// (or non-overlapping) points in 2^(b * t) cells (the points are made again for every pass of the hash table, which is
// cheaper than storing them; no memory grows with n)
long long collision_over(const Kernels& kn, Mem& m, const Tuples& tup, const Params& g, Counters& ctr, long long n);

// BirthdaySpacings: the number of collisions among the spacings of n sorted points of b * t bits. If the
// points don't fit in the memory, they are sorted by the parts of their top bits (made again for every
// part), and their spacings (hashed) go to buckets on the host by the top bits of their hashes, whose
// collisions are counted one bucket at a time.
long long birthday_spacings(const Kernels& kn, Mem& m, const Tuples& tup, const Params& g, Counters& ctr, long long n);

// ClosePairs: the sorted distances (in units of 2^-32) of the close pairs of n points of t coordinates
// (consecutive outputs from the next counters) in the torus, with the maximum norm. TestU01 collects
// the pairs whose jump W = n (n - 1) / 2 * 2^t * d^t (the volume of the ball of the distance d, times
// the pairs; an exponential of mean 1 for the closest pair) is at most max(m, the m-th smallest W).
// They are those among the pairs closer than the distance of W = B, from B = 2m (about 2m pairs),
// enlarged if fewer than m are found (or reduced if more than kCap are, for a very bad generator). If the
// points don't fit in the memory, they are taken by slabs of their first coordinate (see cp_slab); the
// pairs found are the same.
std::vector<uint32_t> close_pairs(const Kernels& kn, Mem& m, const Params& g, Counters& ctr, long long n, int t,
                                  int mm);

// The sum of the terms of the Anderson-Darling statistic of TestU01 of the c sorted keys k (u = (k + 1/2) / 2^64) of
// the ranks off + 1, ..., off + c among n, on GPU (for the fast mode).
double ad_terms_sum(const unsigned long long* k, long long c, long long off, long long n);

// The sum of the terms log(i - prev) of AppearanceSpacings of the c sorted keys k (block << ibits | index), on GPU.
double appear_terms_sum(const unsigned long long* k, long long c, int ibits, long long Q);

// The counts of n observations of the test in nbins categories, from the next counters; an observation
// takes values of the mean and the variance var (for the stride of the threads).
template <class T>
std::vector<unsigned long long> histogram(const Kernels& kn, const T& test, const Params& g, Counters& ctr, long long n,
                                          int nbins, double mean, double var, int extra = 0) {
    unsigned long long* d_hist;
    int* d_overrun;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_hist), sizeof(unsigned long long) * nbins));
    CK(gpuMalloc(reinterpret_cast<void**>(&d_overrun), sizeof(int)));
    CK(gpuMemset(d_hist, 0, sizeof(unsigned long long) * nbins));
    CK(gpuMemset(d_overrun, 0, sizeof(int)));
    const int lds = nbins <= kMaxLdsBins;
    const uint64_t stride = Counters::stride(n, mean, var, extra);
    launch(kn.of(test), kBlocks, kThreads, lds ? sizeof(unsigned) * nbins : 0, test, g, ctr.take(stride), stride, n,
           d_hist, nbins, lds, d_overrun);
    std::vector<unsigned long long> h(nbins);
    int overrun;
    CK(gpuMemcpy(h.data(), d_hist, sizeof(unsigned long long) * nbins, gpuMemcpyDeviceToHost));
    CK(gpuMemcpy(&overrun, d_overrun, sizeof overrun, gpuMemcpyDeviceToHost));
    CK(gpuFree(d_hist));
    CK(gpuFree(d_overrun));
    // far beyond the margin for an ideal generator, so a structure taking too many values (e.g. a gap
    // test on outputs never in the interval) fails
    if (overrun)
        throw TestFailure("a thread ran out of its counters (the observations take far more values than expected)");
    return h;
}

}  // namespace testu01_gpu
