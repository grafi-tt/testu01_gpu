// SPDX-License-Identifier: Apache-2.0
//
// testu01_gpu: the tests of BigCrush, implemented on GPU (LinearComp and LempelZiv on the host) (see README.md for the
// tests and their differences from TestU01).
//
// The tests are those of BigCrush, reimplemented after the source code of TestU01 1.2.3 (so this file
// is also subject to the license of TestU01; see NOTICE) with the same parameters as their instances in
// BigCrush: sknuth_SimpPoker, sknuth_CouponCollector, sknuth_Gap, sknuth_MaxOft, smarsa_CollisionOver,
// smarsa_BirthdaySpacings, snpair_ClosePairs, sknuth_Permutation, sknuth_Run, smarsa_SerialOver,
// sknuth_CollisionPermut, svaria_WeightDistrib, smarsa_Savir2, smarsa_GCD, sstring_HammingWeight2,
// sstring_HammingCorr, sstring_HammingIndep, sstring_Run, sstring_LongestHeadRun, sstring_AutoCor,
// svaria_SampleCorr, svaria_SampleProd, svaria_SampleMean, swalk_RandomWalk1, sstring_PeriodsInStrings and
// svaria_SumCollector, sspectral_Fourier3, scomp_LinearComp, smarsa_MatrixRank, svaria_AppearanceSpacings and
// scomp_LempelZiv (in the order they were added, so that the positions of the earlier ones stay as before). SerialOver,
// Run, the runs of bits, AutoCor and SampleCorr see the single sequence exactly (every thread from a few values before
// its share); the others make their observations from the consecutive positions of every thread (the tests of blocks:
// an observation does not span threads). Where TestU01 takes a statistic of a wrong variance, the right one is taken:
// the number of the runs of bits (sstring_Run, B / 16 for B bits) and SampleCorr (13/144 per term); the runs of bits
// are counted in a fixed number of values instead of until n runs. The other differences: the chi-squares merge the
// classes below 10 expected from the low end (gofs_MergeClasses of TestU01 from both); HammingWeight2
// counts the weights within 12 standard deviations; LongestHeadRun starts every block afresh. Every test
// (and replication) takes the next range of consecutive positions from the first one, i.e. a single
// stream as in TestU01, and every thread runs the test on its own consecutive piece of it; the counts of
// the categories are accumulated in histograms. (Pieces at positions far apart, e.g. differing only in
// the bits 28 and above, would compare outputs of related counters, which a single stream of TestU01
// doesn't, and the low bits of weak counter-based generators fail such comparisons.) The collisions of
// CollisionOver (overlapping t-tuples) and of the spacings of BirthdaySpacings (non-overlapping t-tuples,
// sorted on GPU by rocThrust or Thrust) are counted exactly by a hash table on GPU (in the cache of the GPU, in
// passes over the points), and compared with a Poisson distribution
// (fbar_Poisson1), as TestU01 does for these parameters. Beyond the memory budget, the points are made again
// by parts (see count_equal, sorted_parts and close_pairs), with the same results.
// ClosePairs finds the close pairs of the points in the torus (the maximum norm) in a grid of cells on
// GPU (see close_pairs), and computes the six statistics of TestU01 on the host (NP, mNP, mNP1, mNP2,
// NJumps and mNP2S). The streams differ from those of TestU01, so the p-values agree only statistically.
// As in TestU01, a value in [0, d) is floor(d * u) of u = (x << r) / 2^32 for the output x, i.e. the r
// most significant bits are dropped. The categories with an expected count below 10 are merged with their
// neighbours, and the p-value is that of the chi-square statistic (fbar_ChiSquare2 of TestU01's
// probdist); for MaxOft, that of the sum over the N replications. Fourier3 transforms the sequences of bits
// by rocFFT or cuFFT (in double, so that its statistics agree with those of TestU01 on the same outputs).
//
// The backend is HIP (ROCm: hiprtc, rocFFT, rocThrust), or CUDA if TESTU01_GPU_CUDA is defined (NVRTC, cuFFT,
// Thrust); see gpu.hpp. This file runs the instances of the tests (Battery, a member function run of Session per
// test, of its instance); the instances of the batteries are in batteries.cpp, the kernels are compiled at run time
// for the generator by jit.hip (Generator), the computations on the device memory (the collisions, the sorted keys,
// ClosePairs, the FFTs) are in memory.hip, and the statistics on the host in statistics.cpp.
#include "gpu.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

extern "C" {
#include <fbar.h>
#include <fdist.h>
#include <finv.h>
#include <gofs.h>
#include <gofw.h>
}

#include "device.hpp"
#include "jit.hpp"
#include "memory.hpp"
#include "statistics.hpp"
#include "testu01_gpu.hpp"

namespace testu01_gpu {

namespace {

using detail::Coupon;
using detail::Gap;
using detail::MaxOft;
using detail::Permut;
using detail::Poker;

// the tuples of t values of b bits (of the values x << r), overlapping or not
Tuples tuples(int r, int b, int t, int overlap) {
    return Tuples{r, b, t, overlap, b * t == 64 ? ~UINT64_C(0) : (UINT64_C(1) << (b * t)) - 1};
}

// the tests on the bits of the Hamming tests (sstring): blocks of L bits of ldivs values of s bits and
// the first lmods bits of one more
detail::Hamming hamming(int r, int s, int L, int mode, int h) {
    return detail::Hamming{r, s, L / s, L % s, L, mode, h};
}

int vals_per_block(int s, int L) {
    return L / s + (L % s > 0);
}

// the binomial probabilities of 0..L successes of the probability p
std::vector<double> binomial(int L, double p) {
    std::vector<double> b(L + 1);
    for (int i = 0; i <= L; ++i)
        b[i] = std::exp(std::lgamma(L + 1.0) - std::lgamma(i + 1.0) - std::lgamma(L - i + 1.0) + i * std::log(p) +
                        (L - i) * std::log1p(-p));
    return b;
}

// A run of the battery (Battery::run): the kernels of the generator, its parameters, the options, the device memory,
// the counters of the next positions of the sequence and the summary of the statistics so far, with a member
// function run per test, of its instance.
class Session {
public:
    Session(const Kernels& kn, Mem& mem, const Params& g, const Options& o)
        : kn(kn), mem(mem), g(g), o(o), ctr(o.first) {}

    // an instance of a test
    void run(const PokerParams& p);
    void run(const CouponParams& p);
    void run(const GapParams& p);
    void run(const MaxOftParams& p);
    void run(const CollisionOverParams& p);
    void run(const CollisionParams& p);
    void run(const BirthdaySpacingsParams& p);
    void run(const ClosePairsParams& p);
    void run(const ClosePairsBitMatchParams& p);
    void run(const PermutationParams& p);
    void run(const RunParams& p);
    void run(const SerialOverParams& p);
    void run(const CollisionPermutParams& p);
    void run(const WeightDistribParams& p);
    void run(const Savir2Params& p);
    void run(const GcdParams& p);
    void run(const HammingWeight2Params& p);
    void run(const HammingCorrParams& p);
    void run(const HammingIndepParams& p);
    void run(const BitRunParams& p);
    void run(const LongestHeadRunParams& p);
    void run(const AutoCorParams& p);
    void run(const SampleCorrParams& p);
    void run(const SampleProdParams& p);
    void run(const SampleMeanParams& p);
    void run(const RandomWalk1Params& p);
    void run(const PeriodsInStringsParams& p);
    void run(const SumCollectorParams& p);
    void run(const Fourier3Params& p);
    void run(const LinearCompParams& p);
    void run(const MatrixRankParams& p);
    void run(const AppearanceSpacingsParams& p);
    void run(const LempelZivParams& p);

    // a z-score above the limit of the options: the tests stop
    bool stopped() const { return sum.max_z > o.limit; }

    Summary sum;

private:
    // the time of an instance of a test, reported with its statistics: from start_timer, called at its start
    void start_timer() { t0_ = std::chrono::steady_clock::now(); }
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }

    void emit(const char* name, const std::string& params, Stat kind, double stat, double p, double z, long df = 0,
              double mean = 0);
    void report(const char* name, const std::string& params, Chi2 c);
    void report_normal(const char* name, const std::string& params, double z);
    void report_poisson(const char* name, const std::string& params, long long obs, double mean);
    void report_ad(const char* name, const std::string& params, double a2, double p);
    std::pair<double, double> ad_sorted(long long n, const Launch& f);

    const Kernels& kn;
    Mem& mem;
    const Params& g;
    const Options& o;
    Counters ctr;
    std::chrono::steady_clock::time_point t0_ = std::chrono::steady_clock::now();
};

// the statistic and its p-value, reported (and added to the summary)
void Session::emit(const char* name, const std::string& params, Stat kind, double stat, double p, double z, long df,
                   double mean) {
    sum.add(p, z);
    if (o.report) o.report(Result{name, params, kind, stat, mean, df, p, z, seconds()});
}

// a chi-square of c.df degrees of freedom
void Session::report(const char* name, const std::string& params, Chi2 c) {
    const double p = fbar_ChiSquare2(c.df, 12, c.x);
    emit(name, params, Stat::kChiSquare, c.x, p, (c.x - c.df) / std::sqrt(2.0 * c.df), c.df);
}

// a standard normal z
void Session::report_normal(const char* name, const std::string& params, double z) {
    const double p = fbar_Normal1(z);
    emit(name, params, Stat::kNormal, z, p, std::fabs(z));
}

// the tests on points: the total number of collisions over N replications, against a Poisson distribution of the mean
// N * mu; the p-value is P[X >= observed]
void Session::report_poisson(const char* name, const std::string& params, long long obs, double mean) {
    const double p = fbar_Poisson1(mean, obs);
    emit(name, params, Stat::kPoisson, static_cast<double>(obs), p, (obs - mean) / std::sqrt(mean), 0, mean);
}

// an Anderson-Darling statistic a2 of the p-value p
void Session::report_ad(const char* name, const std::string& params, double a2, double p) {
    emit(name, params, Stat::kAndersonDarling, a2, p,
         p > 0 ? std::max(0.0, -finv_Normal1(std::max(p, 1e-300))) : HUGE_VAL);
}

// MaxOft, SampleProd and SampleMean: the Anderson-Darling test of n values transformed to U(0, 1) by their
// distribution function (as keys of 64 bits, see kuniform), sorted on GPU by parts if they don't fit in
// the memory, and collected on the host
std::pair<double, double> Session::ad_sorted(long long n, const Launch& f) {
    if (o.fast) {  // the terms of the statistic summed on GPU, part by part
        double a2 = 0;
        long long off = 0;
        sorted_parts(kn, mem, n, 64, f, [&](unsigned long long* a, long long c) {
            a2 += ad_terms_sum(a, c, off, n);
            off += c;
        });
        a2 = -static_cast<double>(n) - a2 / static_cast<double>(n);
        return std::pair<double, double>{a2, fbar_AndersonDarling(static_cast<long>(n), a2)};
    }
    std::vector<unsigned long long> keys;
    keys.reserve(n);
    sorted_parts(kn, mem, n, 64, f, [&](unsigned long long* a, long long c) {
        const size_t at = keys.size();
        keys.resize(at + c);
        if (c) CK(gpuMemcpy(keys.data() + at, a, sizeof(unsigned long long) * c, gpuMemcpyDeviceToHost));
    });
    std::vector<double> v(n + 1);  // the arrays of TestU01 start at 1
    for (long long i = 0; i < n; ++i) v[i + 1] = (static_cast<double>(keys[i]) + 0.5) * 0x1p-64;
    const double a2 = gofs_AndersonDarling(v.data(), static_cast<long>(n));
    return std::pair<double, double>{a2, fbar_AndersonDarling(static_cast<long>(n), a2)};
}

void Session::run(const PokerParams& s) {
    std::string params;  // the parameters of the current statistic
    const long long n = s.n;
    start_timer();
    const auto h = histogram(kn, Poker{s.r, s.d, s.k}, g, ctr, n, s.k + 1, s.k, 0);
    params = std::format("n={} r={} d={} k={}", n, s.r, s.d, s.k);
    report("poker", params, chi2(h, poker_prob(s.d, s.k), n));
}

void Session::run(const CouponParams& s) {
    std::string params;  // the parameters of the current statistic
    const int r = s.r, d = s.d;
    const long long n = s.n;
    const int tmax = lump_point(
        [&](int t) {
            const auto p = coupon_prob(d, t);
            return p[t];
        },
        n, d, 4000);
    // the values until all d appear: a sum of geometric numbers of the probabilities (d - c) / d
    double mean = 0, var = 0;
    for (int c = 0; c < d; ++c) {
        const double p = static_cast<double>(d - c) / d;
        mean += 1 / p;
        var += (1 - p) / (p * p);
    }
    start_timer();
    const auto h = histogram(kn, Coupon{r, d, tmax}, g, ctr, n, tmax + 1, mean, var);
    params = std::format("n={} r={} d={}", n, r, d);
    report("coupon", params, chi2(h, coupon_prob(d, tmax), n));
}

void Session::run(const GapParams& s) {
    std::string params;  // the parameters of the current statistic
    const long long n = s.n;
    const double w = std::ldexp(1.0, -s.lg_beta);
    const int tmax = lump_point([&](int t) { return std::pow(1 - w, t); }, n, 1, 1 << 20);
    start_timer();
    // the values per gap (including the one in the interval): geometric of the probability w
    const auto h = histogram(kn, Gap{s.r, tmax, 0, UINT64_C(1) << (32 - s.lg_beta)}, g, ctr, n, tmax + 1, 1 / w,
                             (1 - w) / (w * w));
    params = std::format("n={} r={} beta=2^-{}", n, s.r, s.lg_beta);
    report("gap", params, chi2(h, gap_prob(w, tmax), n));
}

void Session::run(const MaxOftParams& s) {
    std::string params;  // the parameters of the current statistic
    const int d = s.d;
    const long long n = s.n;
    start_timer();
    Chi2 all{0, 0};
    std::vector<double> ps;               // the p-values of the AD tests of the replications
    std::pair<double, double> one{0, 0};  // the AD statistic and the p-value of the last one
    for (int rep = 0; rep < s.N; ++rep) {
        Counters again = ctr;  // the same counters, for the AD test of the same maxima
        const auto h = histogram(kn, MaxOft{d, s.t}, g, ctr, n, d, s.t, 0);
        const Chi2 c = chi2(h, std::vector<double>(d, 1.0 / d), n);
        all.x += c.x;
        all.df += c.df;
        const uint64_t stride = Counters::stride(n, s.t, 0), base = again.take(stride);
        one = ad_sorted(n, [&](const Sink& sk) {
            launch(kn.uniform, kBlocks, kThreads, 0, 2, 0, s.t, g, base, stride, n, static_cast<const double*>(nullptr),
                   0, 0.0, sk);
        });
        ps.push_back(one.second);
    }
    params = std::format("N={} n={} d={} t={}", s.N, n, d, s.t);
    report("maxoft", params, all);
    // the AD test of the maxima against x^t (Bas of TestU01): that of the N p-values, or for N = 1 of the
    // replication
    const auto ad = s.N == 1 ? one : anderson_darling(ps);
    report_ad("maxoft", params + " AD", ad.first, ad.second);
}

void Session::run(const CollisionOverParams& s) {
    std::string params;  // the parameters of the current statistic
    const int N = s.N;
    const long long n = s.n;
    const double k = std::ldexp(1.0, s.b * s.t);
    const double mu = n + k * std::expm1(n * std::log1p(-1 / k));  // expected collisions of n points in k cells
    start_timer();
    long long c = 0;
    for (int rep = 0; rep < N; ++rep) {
        c += collision_over(kn, mem, tuples(s.r, s.b, s.t, 1), g, ctr, n);
        if ((c - (rep + 1) * mu) / std::sqrt((rep + 1) * mu) > o.limit) {  // already far above its mean
            sum.add(0, (c - (rep + 1) * mu) / std::sqrt((rep + 1) * mu));
            return;
        }
    }
    params = std::format("N={} n={} r={} d=2^{} t={}", N, n, s.r, s.b, s.t);
    report_poisson("collover", params, c, N * mu);
}

void Session::run(const CollisionParams& s) {
    std::string params;  // the parameters of the current statistic
    // sknuth_Collision: the collisions of n non-overlapping points of t values in d^t cells (d = 2^b), against
    // the Poisson distribution of TestU01 for n > 1e5 and n <= 0.1 k (smultin_CreateCollisions), of the mean
    // n - k + k (1 - 1/k)^n, summed over N
    const long long n = s.n;
    const double k = std::ldexp(1.0, s.b * s.t);
    if (n <= 100000 || n > 0.1 * k) throw TestFailure("kcollision: n out of the range of the Poisson approximation");
    const double mu = n + k * std::expm1(n * std::log1p(-1 / k));
    start_timer();
    long long c = 0;
    for (int rep = 0; rep < s.N; ++rep) c += collision_over(kn, mem, tuples(s.r, s.b, s.t, 0), g, ctr, n);
    params = std::format("N={} n={} r={} d=2^{} t={}", s.N, n, s.r, s.b, s.t);
    report_poisson("kcoll", params, c, s.N * mu);
}

void Session::run(const BirthdaySpacingsParams& s) {
    std::string params;  // the parameters of the current statistic
    const long long n = s.n;
    const double k = std::ldexp(1.0, s.b * s.t);
    const double lambda = static_cast<double>(n) * n * n / (4 * k);  // expected collisions of the spacings
    start_timer();
    long long c = 0;
    for (int rep = 0; rep < s.N; ++rep) {
        c += birthday_spacings(kn, mem, tuples(s.r, s.b, s.t, 0), g, ctr, n);
        if ((c - (rep + 1) * lambda) / std::sqrt((rep + 1) * lambda) > o.limit) {
            sum.add(0, (c - (rep + 1) * lambda) / std::sqrt((rep + 1) * lambda));
            return;
        }
    }
    params = std::format("N={} n={} r={} d=2^{} t={}", s.N, n, s.r, s.b, s.t);
    report_poisson("birthday", params, c, s.N * lambda);
}

void Session::run(const ClosePairsParams& s) {
    std::string params;  // the parameters of the current statistic
    const int m = 30;
    const long long n = s.n;
    start_timer();
    std::vector<std::vector<uint32_t>> reps;
    for (int rep = 0; rep < s.N; ++rep) reps.push_back(close_pairs(kn, mem, g, ctr, n, s.t, m));
    for (const CpStats& c : close_pairs_stats(reps, n, s.t, m)) {
        if (!s.np2s && c.name == "mNP2S") continue;
        params = std::format("N={} n={} t={} m={} {}", s.N, n, s.t, m, c.name);
        emit("cpairs", params, Stat::kClosePairs, c.stat, c.p, 0);
    }
}

void Session::run(const ClosePairsBitMatchParams& sv) {
    std::string params;  // the parameters of the current statistic
    // ClosePairsBitMatch (snpair_ClosePairsBitMatch): N times n points of k coordinates (consecutive values u =
    // (x << r) / 2^32, not on the torus); the distance of a pair is the least over the coordinates of the number of
    // their equal leading bits (2 * 64 for equal coordinates, as TestU01 with 64-bit longs), and MaxY the largest
    // of all the pairs, against Prob[max over N n (n - 1) / 2 pairs <= MaxY] of the distance of a pair, P[Y >= y] =
    // 2^(-k y). MaxY is the largest y for which two points have the same top y bits of every coordinate: found by a
    // binary search of the collisions of the keys of the top y bits of the k coordinates (k y <= 64 bits; beyond,
    // MaxY is the lower bound 64 / k, as the pairs so close are improbable for k > 2)
    const int k = sv.k;
    const long long n = sv.n;
    const int ymax = std::min(32 - sv.r, 64 / k);
    start_timer();
    int maxy = 0;
    for (int rep = 0; rep < sv.N; ++rep) {
        const uint64_t stride = Counters::stride(n, k, 0), base = ctr.take(stride);
        const auto collide = [&](int y) {
            const Tuples tup = tuples(sv.r, y, k, 0);
            return count_equal(kn, mem, n, [&](const Sink& sk) {
                       launch(kn.points, kBlocks, kThreads, 0, tup, g, base, stride, n, sk);
                   }) > 0;
        };
        int lo = 0, hi = ymax;  // collide(lo) (y = 0: every pair), the largest y in [lo, hi] with a collision
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (collide(mid))
                lo = mid;
            else
                hi = mid - 1;
        }
        // equal points in all their bits (only for k <= 2, with 32 - r bits): equal coordinates, as TestU01
        int y = lo;
        if (y == 32 - sv.r && k * (32 - sv.r) <= 64) y = 128;
        maxy = std::max(maxy, y);
    }
    const double pairs = static_cast<double>(sv.N) * n * (n - 1) / 2;
    const double z1 = std::exp2(-static_cast<double>(k) * (maxy + 1));
    double pl, pr;
    if (z1 > DBL_EPSILON) {
        pl = std::exp(std::log1p(-z1) * pairs);
        pr = 1 - pl;
    } else {
        pr = z1 * pairs;
        pl = 1 - pr;
    }
    params = std::format("N={} n={} r={} k={} maxy={}", sv.N, n, sv.r, k, maxy);
    emit("cpbitm", params, Stat::kDiscrete, static_cast<double>(maxy), gofw_pDisc(pl, pr), 0);
}

void Session::run(const PermutationParams& s) {
    std::string params;  // the parameters of the current statistic
    const long long n = s.n;
    int cells = 1;
    for (int i = 2; i <= s.t; ++i) cells *= i;
    start_timer();
    const auto h = histogram(kn, Permut{s.r, s.t}, g, ctr, n, cells, s.t, 0);
    params = std::format("n={} r={} t={}", n, s.r, s.t);
    // the chi-square of TestU01 (Delta = 1), whose correction of the mean is negligible here
    report("permut", params, chi2(h, std::vector<double>(cells, 1.0 / cells), n));
}

void Session::run(const RunParams& s) {
    std::string params;  // the parameters of the current statistic
    // the modified chi-square of Knuth (TestU01 sknuth_Run) over N sequences of n values, against
    // the chi-square of 6N degrees of freedom (as BigCrush takes the p-value of the sum)
    static const double A[6][6] = {{4529.35365, 9044.90208, 13567.9452, 18091.2672, 22614.7139, 27892.1588},
                                   {9044.90208, 18097.0254, 27139.4552, 36186.6493, 45233.8198, 55788.8311},
                                   {13567.9452, 27139.4552, 40721.3320, 54281.2656, 67852.0446, 83684.5705},
                                   {18091.2672, 36186.6493, 54281.2656, 72413.6082, 90470.0789, 111580.110},
                                   {22614.7139, 45233.8198, 67852.0446, 90470.0789, 113261.815, 139475.555},
                                   {27892.1588, 55788.8311, 83684.5705, 111580.110, 139475.555, 172860.170}};
    static const double B[6] = {1.0 / 6, 5.0 / 24, 11.0 / 120, 19.0 / 720, 29.0 / 5040, 1.0 / 840};
    unsigned long long* d_cnt;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_cnt), sizeof(unsigned long long) * 6));
    const long long n = s.n;
    start_timer();
    std::vector<double> khi;
    // the N sequences of n values one after the other, as TestU01
    const uint64_t start0 = ctr.take((s.N * n + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    for (int rep = 0; rep < s.N; ++rep) {
        CK(gpuMemset(d_cnt, 0, sizeof(unsigned long long) * 6));
        const uint64_t start = start0 + static_cast<uint64_t>(rep) * n;
        launch(kn.krun, kBlocks, kThreads, 0, g, start, n, s.r, static_cast<int>(s.up), d_cnt);
        unsigned long long c[6];
        CK(gpuMemcpy(c, d_cnt, sizeof c, gpuMemcpyDeviceToHost));
        double k = 0;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) k += A[i][j] * (c[i] - n * B[i]) * (c[j] - n * B[j]);
        khi.push_back(k / (n - 6.0));
    }
    params = std::format("N={} n={} r={} {}", s.N, n, s.r, s.up ? "up" : "down");
    report("run", params, Chi2{sum_stat(khi), 6L * s.N});
    CK(gpuFree(d_cnt));
}

void Session::run(const SerialOverParams& s) {
    std::string params;  // the parameters of the current statistic
    // SerialOver (N = 1, d = 256, t = 3): the chi-square X of the overlapping 3-tuples minus that of the
    // 2-tuples (circular, as TestU01), against the chi-square of k - k1 degrees of freedom (Good)
    const int r = s.r, b = s.b, t = s.t;
    const long long n = s.n;
    const uint64_t k = UINT64_C(1) << (b * t), k1 = UINT64_C(1) << (b * (t - 1));
    start_timer();
    unsigned *d_cnt, *d_cnt1;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_cnt), sizeof(unsigned) * k));
    CK(gpuMalloc(reinterpret_cast<void**>(&d_cnt1), sizeof(unsigned) * k1));
    CK(gpuMemset(d_cnt, 0, sizeof(unsigned) * k));
    CK(gpuMemset(d_cnt1, 0, sizeof(unsigned) * k1));
    const uint64_t start = ctr.take((n + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    launch(kn.serial, kBlocks, kThreads, 0, g, start, n, r, b, t, d_cnt, d_cnt1);
    std::vector<unsigned> c(k), c1(k1);
    CK(gpuMemcpy(c.data(), d_cnt, sizeof(unsigned) * k, gpuMemcpyDeviceToHost));
    CK(gpuMemcpy(c1.data(), d_cnt1, sizeof(unsigned) * k1, gpuMemcpyDeviceToHost));
    CK(gpuFree(d_cnt));
    CK(gpuFree(d_cnt1));
    // the chi-square of the counts of the cells, by the same floating-point operations as TestU01
    // (CalcPowDivEqual of smultin.c, the cells in their order): for the t-tuples, the terms (c - e)^2 / e
    // summed if 6 e <= k (its precomputed table, flagTab), else the (c - e)^2 summed and divided by e; for the
    // (t - 1)-tuples always the latter
    const auto pearson = [n](const std::vector<unsigned>& v, bool table) {
        const double e = static_cast<double>(n) / v.size();
        double x = 0;
        if (!table || 6.0 * e > static_cast<double>(v.size())) {
            for (const unsigned ci : v) {
                const double d = ci - e;
                x += d * d;
            }
            return x / e;
        }
        for (const unsigned ci : v) {
            const double d = ci - e;
            x += d * d / e;
        }
        return x;
    };
    params = std::format("n={} r={} d={} t={}", n, r, 1 << b, t);
    // standardized by the corrected mean and standard deviation of Read and Cressie, as TestU01
    // (smultin_PowDivMomCorChi for Delta = 1, of k - k1 cells): x = (X - X1 - mu) / sigma
    const double kk = static_cast<double>(k - k1), nn = static_cast<double>(n);
    const double sigma = std::sqrt(1.0 + (2.0 - 2.0 * kk - kk * kk + kk * kk) / (2.0 * nn * (kk - 1.0)));
    const double mu = (kk - 1.0) * (1.0 - sigma);
    const double x = (pearson(c, true) - pearson(c1, false) - mu) / sigma;
    report("serial", params, Chi2{x, static_cast<long>(k - k1)});
}

void Session::run(const CollisionPermutParams& s) {
    std::string params;  // the parameters of the current statistic
    // CollisionPermut (N = 20, n = 2e7, t = 14): collisions of the orders of 14 values among 14! cells
    const int N = s.N, r = s.r, t = s.t;
    const long long n = s.n;
    double k = 1;
    for (int i = 2; i <= t; ++i) k *= i;
    const double mu = n + k * std::expm1(n * std::log1p(-1 / k));
    start_timer();
    long long c = 0;
    for (int rep = 0; rep < N; ++rep) {
        const uint64_t stride = Counters::stride(n, t, 0), base = ctr.take(stride);
        c += count_equal(kn, mem, n, [&](const Sink& sk) {
            launch(kn.perm_points, kBlocks, kThreads, 0, r, t, g, base, stride, n, sk);
        });
        if ((c - (rep + 1) * mu) / std::sqrt((rep + 1) * mu) > o.limit) {
            sum.add(0, (c - (rep + 1) * mu) / std::sqrt((rep + 1) * mu));
            return;
        }
    }
    params = std::format("N={} n={} r={} t={}", N, n, r, t);
    report_poisson("collperm", params, c, N * mu);
}

void Session::run(const WeightDistribParams& s) {
    std::string params;  // the parameters of the current statistic
    // WeightDistrib (N = 1, n = 2e7, k = 256, alpha = 0): the binomial number of values below beta
    const int k = s.k;
    const long long n = s.n;
    const double p = std::ldexp(1.0, -s.lg_beta);
    std::vector<double> prob(k + 1);
    for (int i = 0; i <= k; ++i)
        prob[i] = std::exp(std::lgamma(k + 1.0) - std::lgamma(i + 1.0) - std::lgamma(k - i + 1.0) + i * std::log(p) +
                           (k - i) * std::log1p(-p));
    start_timer();
    const auto h = histogram(kn, detail::Weight{s.r, k, UINT64_C(1) << (32 - s.lg_beta)}, g, ctr, n, k + 1, k, 0);
    params = std::format("n={} r={} k={} beta=2^-{}", n, s.r, k, s.lg_beta);
    report("weight", params, chi2(h, prob, n));
}

void Session::run(const Savir2Params& sv) {
    std::string params;  // the parameters of the current statistic
    // Savir2 (N = 10, n = 1e7, r = 10, m = 2^20, t = 30): the sum of the chi-squares of the N replications
    const int N = sv.N, r = sv.r, t = sv.t;
    const long long m = 1LL << sv.lg_m, n = sv.n;
    std::vector<double> pr(m + 2, 0.0);
    for (long long j = 1; j <= m; ++j) pr[j] = 1.0 / m;
    for (int i = 2; i <= t; ++i)
        for (long long j = m; j >= 1; --j) pr[j] = pr[j + 1] + pr[j] / j;
    long long msup = 1;
    while (pr[msup] > 1e-15) ++msup;
    --msup;
    std::vector<double> prob(pr.begin(), pr.begin() + msup + 1);
    prob[0] = 0;
    double tail = 0;
    for (long long j = msup + 1; j <= m; ++j) tail += pr[j];
    prob[msup] += tail;  // the values above msup are counted at msup
    start_timer();
    Chi2 all{0, 0};
    for (int rep = 0; rep < N; ++rep) {
        const auto h = histogram(kn, detail::Savir2{r, t, m, msup}, g, ctr, n, static_cast<int>(msup + 1), t, 0);
        const Chi2 c = chi2(h, prob, n);
        all.x += c.x;
        all.df += c.df;
    }
    params = std::format("N={} n={} r={} m=2^{} t={}", N, n, r, sv.lg_m, t);
    report("savir2", params, all);
}

void Session::run(const GcdParams& sv) {
    std::string params;  // the parameters of the current statistic
    // GCD: the gcd of pairs of s-bit values against 6 / (pi^2 j^2), lumped at jmax, summed over N
    const int N = sv.N, r = sv.r, s = sv.s;
    const long long n = sv.n;
    const double c1 = 6 / (M_PI * M_PI);
    const int jmax = 1 + static_cast<int>(std::sqrt(c1 * n / kMinExpected));
    std::vector<double> prob(jmax + 1, 0.0);
    double acc = 0;
    for (int j = 1; j < jmax; ++j) acc += prob[j] = c1 / (static_cast<double>(j) * j);
    prob[jmax] = 1 - acc;
    start_timer();
    Chi2 all{0, 0};
    for (int rep = 0; rep < N; ++rep) {
        // a pair with a zero is drawn again: the pairs per observation are geometric of the probability q of no
        // zero
        const double q = std::pow(1 - std::ldexp(1.0, -s), 2);
        const auto h = histogram(kn, detail::Gcd{r, s, jmax}, g, ctr, n, jmax + 1, 2 / q, 4 * (1 - q) / (q * q));
        const Chi2 c = chi2(h, prob, n);
        all.x += c.x;
        all.df += c.df;
    }
    params = std::format("N={} n={} r={} s={}", N, n, r, s);
    report("gcd", params, all);
}

void Session::run(const HammingWeight2Params& sv) {
    std::string params;  // the parameters of the current statistic
    // HammingWeight2 (N = 10, n = 1e9 bits, s = 3, L = 1e6): sum over the K = n / L blocks of the N
    // replications of (weight - L/2)^2 * 4 / L, a chi-square of N K degrees of freedom; the weights are
    // counted within L/2 +- h (12 standard deviations), the farther ones at the ends
    const int N = sv.N, r = sv.r, s = sv.s, L = sv.L,
              h = static_cast<int>(std::ceil(6 * std::sqrt(static_cast<double>(L))));
    const long long K = sv.n / L;
    start_timer();
    const auto hist = histogram(kn, hamming(r, s, L, 2, h), g, ctr, N * K, 2 * h + 1, vals_per_block(s, L), 0);
    double x = 0;
    for (int c = 0; c <= 2 * h; ++c) x += hist[c] * static_cast<double>(c - h) * (c - h);
    params = std::format("N={} n={} r={} s={} L={}", N, K * L, r, s, L);
    report("hamweight", params, Chi2{x * 4.0 / L, N * K});
}

void Session::run(const HammingCorrParams& c) {
    std::string params;  // the parameters of the current statistic
    // HammingCorr (N = 1, r = 10, s = 10): the correlation of the weights of consecutive blocks,
    // sum (2 X_i - L)(2 X_{i+1} - L) / (L sqrt(pairs)), a standard normal
    const int r = c.r, s = c.s, L = c.L;
    const long long n = c.n;
    start_timer();
    // (a thread's first block starts its pairs: one block more per thread)
    const auto hist = histogram(kn, hamming(r, s, L, 0, 0), g, ctr, n, (L + 1) * (L + 1), vals_per_block(s, L), 0,
                                vals_per_block(s, L));
    double acc = 0, pairs = 0;
    for (int i = 0; i <= L; ++i)
        for (int j = 0; j <= L; ++j) {
            const double m = static_cast<double>(hist[i * (L + 1) + j]);
            acc += m * (2.0 * i - L) * (2.0 * j - L);
            pairs += m;
        }
    params = std::format("n={} r={} s={} L={}", n, r, s, L);
    report_normal("hamcorr", params, acc / (L * std::sqrt(pairs)));
}

void Session::run(const HammingIndepParams& c) {
    std::string params;  // the parameters of the current statistic
    // HammingIndep (d = 0): the chi-square of the (L + 1)^2 pairs of the weights of non-overlapping
    // pairs of blocks against the binomial products, the cells of an expected count of at least 10 as
    // classes and the others merged into one (into the last class if below 10), summed over N
    const long long n = c.n;
    const int L = c.L;
    const auto b = binomial(L, 0.5);
    start_timer();
    Chi2 all{0, 0};
    for (int rep = 0; rep < c.N; ++rep) {
        const auto hist =
            histogram(kn, hamming(c.r, c.s, L, 1, 0), g, ctr, n, (L + 1) * (L + 1), 2 * vals_per_block(c.s, L), 0);
        std::vector<double> eo, oo;
        double ze = 0, zo = 0;
        for (int i = 0; i <= L; ++i)
            for (int j = 0; j <= L; ++j) {
                const double ex = static_cast<double>(n) * b[i] * b[j], ob = static_cast<double>(hist[i * (L + 1) + j]);
                if (ex >= kMinExpected) {
                    eo.push_back(ex);
                    oo.push_back(ob);
                } else {
                    ze += ex;
                    zo += ob;
                }
            }
        if (ze >= kMinExpected || eo.empty()) {
            eo.push_back(ze);
            oo.push_back(zo);
        } else {
            eo.back() += ze;
            oo.back() += zo;
        }
        for (size_t i = 0; i < eo.size(); ++i) all.x += (oo[i] - eo[i]) * (oo[i] - eo[i]) / eo[i];
        all.df += static_cast<long>(eo.size()) - 1;
    }
    params = std::format("N={} n={} r={} s={} L={}", c.N, n, c.r, c.s, L);
    report("hamindep", params, all);
}

void Session::run(const BitRunParams& sv) {
    std::string params;  // the parameters of the current statistic
    // the runs of bits (sstring_Run, N = 1, n = 2e9 runs, s = 3): the lengths of the runs of 0s and of 1s
    // (lumped at k) against 2^-j, a chi-square of 2(k - 1) degrees of freedom as TestU01 computes it, for
    // the bits of 4n / s values (TestU01 takes the bits until n runs of 1s); and the number of runs of 1s
    // against its mean B / 4 and variance B / 16 for B bits (the starts of the runs of 1s are pairwise
    // independent but for adjacent bits; TestU01 takes the bits for n runs, of the variance 8n instead of 4n)
    unsigned long long* d_cnt;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_cnt), sizeof(unsigned long long) * 80));
    const int r = sv.r, s = sv.s;
    const long long nr = sv.n, nv = (4 * nr + s - 1) / s;
    const int k = 1 + static_cast<int>(std::log2(nr / kMinExpected));
    if (k > 40) throw TestFailure("bitrun: too many classes");
    start_timer();
    CK(gpuMemset(d_cnt, 0, sizeof(unsigned long long) * 80));
    const uint64_t start = ctr.take((nv + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    launch(kn.bitrun, kBlocks, kThreads, 0, g, start, nv, r, s, k, d_cnt);
    std::vector<unsigned long long> c(2 * k);
    CK(gpuMemcpy(c.data(), d_cnt, sizeof(unsigned long long) * 2 * k, gpuMemcpyDeviceToHost));
    double x = 0, runs1 = 0;
    for (int b = 0; b < 2; ++b) {
        double tot = 0;
        for (int j = 0; j < k; ++j) tot += c[b * k + j];
        if (b == 1) runs1 = tot;
        for (int j = 1; j <= k; ++j) {
            const double pj = std::ldexp(1.0, -std::min(j, k - 1)), ex = tot * pj, d = c[b * k + j - 1] - ex;
            x += d * d / (ex * (1 - pj));
        }
    }
    const double bits = static_cast<double>(nv) * s;
    params = std::format("n={} r={} s={} runs", nr, r, s);
    report("bitrun", params, Chi2{x, 2L * (k - 1)});
    params = std::format("n={} r={} s={} count", nr, r, s);
    report_normal("bitrun", params, (bits / 4 - runs1) / std::sqrt(bits / 16));
    CK(gpuFree(d_cnt));
}

void Session::run(const LongestHeadRunParams& sv) {
    std::string params;  // the parameters of the current statistic
    // LongestHeadRun (N = 1, n = 1000 blocks, s = 3, L = 1e7 + 20 bits): the longest run of 1s in every
    // block against the asymptotic distribution of TestU01 (a chi-square), and the longest of all
    // against that of n L bits (a discrete p-value)
    const auto plhr = [](long j, double lnl) {
        double t = (j + 1) * M_LN2 - lnl;
        const double x = std::exp(-std::exp(-t));
        t += M_LN2;
        return std::exp(-std::exp(-t)) - x;
    };
    long long* d_long;
    const int r = sv.r, s = sv.s;
    const long long nb = sv.n, K = sv.L / s, L = K * s;
    std::vector<double> prob;
    double cdf = 0;
    for (long j = 0; j < 1000; ++j) {
        const double pj = plhr(j, std::log(static_cast<double>(L)));
        prob.push_back(pj);
        cdf += pj;
        if (pj <= DBL_EPSILON && cdf > 0.5) break;
    }
    prob.back() = 1 - (cdf - prob.back());
    const int jhigh = static_cast<int>(prob.size()) - 1;
    start_timer();
    CK(gpuMalloc(reinterpret_cast<void**>(&d_long), sizeof(long long) * nb));
    const uint64_t start = ctr.take((nb * K + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    launch(kn.longhead, static_cast<unsigned>(nb), kThreads, 0, g, start, K, r, s, d_long);
    std::vector<long long> lg(nb);
    CK(gpuMemcpy(lg.data(), d_long, sizeof(long long) * nb, gpuMemcpyDeviceToHost));
    CK(gpuFree(d_long));
    std::vector<unsigned long long> h(jhigh + 1, 0);
    long long top = 0;
    for (const long long x : lg) {
        ++h[std::min<long long>(x, jhigh)];
        top = std::max(top, x);
    }
    params = std::format("n={} r={} s={} L={}", nb, r, s, L);
    report("longhead", params, chi2(h, prob, nb));
    const double lnall = std::log(static_cast<double>(nb) * L);
    double cl = 0, cprev = 0;
    for (long j = 0; j <= top; ++j) {
        cprev = cl;
        cl += plhr(j, lnall);
    }
    const double p = gofw_pDisc(cl, 1 - cprev);
    params = std::format("n={} r={} s={} longest={}", nb, r, s, top);
    emit("longhead", params, Stat::kDiscrete, static_cast<double>(top), p, 0);
}

void Session::run(const AutoCorParams& c) {
    std::string params;  // the parameters of the current statistic
    // AutoCor: the differing bits A at the distance d over K = (n - d) / s values of s bits, 2 (A - K s / 2) /
    // sqrt(K s) a standard normal, summed over N (divided by sqrt(N))
    unsigned long long* d_cnt;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_cnt), sizeof(unsigned long long)));
    const int N = c.N, s = c.s;
    const long long nbits = c.n, K = (nbits - c.d) / s;
    // as TestU01: the replications one after the other, of M - 1 + K values each (M = d / s + 2); TestU01 cuts
    // n to d + K s, so its statistic takes the K s pairs of bits compared
    const long long per = K + c.d / s + 1;
    const uint64_t start0 = ctr.take((N * per + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    start_timer();
    std::vector<double> zs;
    for (int rep = 0; rep < N; ++rep) {
        CK(gpuMemset(d_cnt, 0, sizeof(unsigned long long)));
        const uint64_t start = start0 + static_cast<uint64_t>(rep) * per;
        launch(kn.autocor, kBlocks, kThreads, 0, g, start, K, c.r, s, c.d, d_cnt);
        unsigned long long A;
        CK(gpuMemcpy(&A, d_cnt, sizeof A, gpuMemcpyDeviceToHost));
        const double m = static_cast<double>(K) * s;
        zs.push_back(2.0 * (A - m / 2) / std::sqrt(m));
    }
    params = std::format("N={} n={} r={} s={} d={}", N, nbits, c.r, s, c.d);
    report_normal("autocor", params, sum_stat(zs) / std::sqrt(static_cast<double>(N)));
    CK(gpuFree(d_cnt));
}

void Session::run(const SampleCorrParams& sv) {
    std::string params;  // the parameters of the current statistic
    // SampleCorr (N = 1, n = 2e9): the sum of u_{i-k} u_i - 1/4 over n - k terms, of the variance 13/144 per
    // term (7/144, and 1/48 with each of the two terms sharing a value; TestU01 takes 1/12, so that its
    // statistic has the variance 13/12)
    double* d_sum;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_sum), sizeof(double)));
    const int k = sv.k;
    const long long n = sv.n;
    start_timer();
    CK(gpuMemset(d_sum, 0, sizeof(double)));
    const uint64_t start = ctr.take((n + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    launch(kn.samplecorr, kBlocks, kThreads, 0, g, start, n, 0, k, d_sum);
    double sm;
    CK(gpuMemcpy(&sm, d_sum, sizeof sm, gpuMemcpyDeviceToHost));
    params = std::format("n={} r=0 k={}", n, k);
    report_normal("samplecorr", params, sm * 12.0 / std::sqrt(13.0 * (n - k)));
    CK(gpuFree(d_sum));
}

void Session::run(const SampleProdParams& sv) {
    std::string params;  // the parameters of the current statistic
    // SampleProd (r = 0): for each of N replications, the AD test of the n products of t values against FDistProd;
    // then the AD test of the N p-values, or for N = 1 that of the replication (as TestU01 reports it)
    const int c[2] = {sv.N, sv.t};
    const long long n = sv.n;
    start_timer();
    std::vector<double> ps;
    std::pair<double, double> one{0, 0};  // the statistic and the p-value of the last replication
    for (int rep = 0; rep < c[0]; ++rep) {
        const uint64_t stride = Counters::stride(n, c[1], 0);
        const uint64_t base = ctr.take(stride);
        one = ad_sorted(n, [&](const Sink& sk) {
            launch(kn.uniform, kBlocks, kThreads, 0, 0, 0, c[1], g, base, stride, n,
                   static_cast<const double*>(nullptr), 0, 0.0, sk);
        });
        ps.push_back(one.second);
    }
    const auto ad = c[0] == 1 ? one : anderson_darling(ps);
    params = std::format("N={} n={} r=0 t={}", c[0], n, c[1]);
    report_ad("sprod", params, ad.first, ad.second);
}

void Session::run(const SampleMeanParams& sv) {
    std::string params;  // the parameters of the current statistic
    // SampleMean (N = 2e7 sums of n = 30 values, r = 0 and 10): the AD test of the N sums against the
    // Irwin-Hall distribution (by a table of it and its density, see kuniform)
    const int m = sv.n, ntab = 1 << 16, r = sv.r;
    const double hstep = static_cast<double>(m) / (ntab - 1);
    std::vector<double> tab(2 * ntab);
    {
        const auto ih = [m](long double x, int deg) {  // sum_k (-1)^k C(m, k) (x - k)^deg / deg!, x <= m / 2
            long double s = 0, c = 1, f = 1;
            for (int i = 2; i <= deg; ++i) f *= i;
            for (int k = 0; k <= m && k <= x; ++k) {
                s += (k & 1 ? -c : c) * std::pow(x - k, static_cast<long double>(deg));
                c = c * (m - k) / (k + 1);
            }
            return s / f;
        };
        for (int i = 0; i < ntab; ++i) {
            const long double x = static_cast<long double>(i) * m / (ntab - 1);
            const bool low = x <= m / 2.0L;
            const long double y = low ? x : m - x;
            tab[2 * i] = static_cast<double>(low ? ih(y, m) : 1 - ih(y, m));
            tab[2 * i + 1] = static_cast<double>(ih(y, m - 1));
        }
    }
    double* d_tab;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_tab), sizeof(double) * tab.size()));
    CK(gpuMemcpy(d_tab, tab.data(), sizeof(double) * tab.size(), gpuMemcpyHostToDevice));
    const long long n = sv.N;
    start_timer();
    const uint64_t stride = Counters::stride(n, m, 0);
    const uint64_t base = ctr.take(stride);
    const auto ad = ad_sorted(n, [&](const Sink& sk) {
        launch(kn.uniform, kBlocks, kThreads, 0, 1, r, m, g, base, stride, n, static_cast<const double*>(d_tab), ntab,
               hstep, sk);
    });
    CK(gpuFree(d_tab));
    params = std::format("N={} n={} r={}", n, m, r);
    report_ad("smean", params, ad.first, ad.second);
}

void Session::run(const RandomWalk1Params& c) {
    std::string params;  // the parameters of the current statistic
    // RandomWalk1 (N = 1, L0 = L1 = L): the chi-squares of the statistics H, M, J, R and C of n walks
    // against the expected numbers of TestU01 (CalcNbExp of swalk.c)
    const long long n = c.n;
    const long L = c.L, L2 = L / 2;
    const double nl = static_cast<double>(n), epsn = 1e-16 * nl;
    const auto bin = [](long m, long k) {
        return std::exp(std::lgamma(m + 1.0) - std::lgamma(k + 1.0) - std::lgamma(m - k + 1.0) - m * M_LN2);
    };
    std::vector<std::vector<double>> ex(5, std::vector<double>(L + 1, 0.0));
    auto &H = ex[0], &M = ex[1], &J = ex[2], &R = ex[3], &C = ex[4];
    H[L2] = nl * bin(L, L2);
    for (long i = L2; i > 0 && H[i] > epsn; --i) H[i - 1] = H[i] * i / (L - i + 1);
    for (long i = L2; i < L && H[i] > epsn; ++i) H[i + 1] = H[i] * (L - i) / (i + 1);
    M[0] = H[L2];
    for (long i = 0; i < L && M[i] > epsn; i += 2) M[i + 2] = M[i + 1] = M[i] * ((L - i) / 2) / ((L + i) / 2 + 1);
    J[0] = J[L] = M[0];
    for (long i = 0; i < L2 && J[i] > epsn; i += 2)
        J[L - i - 2] = J[i + 2] = J[i] * ((L - i) / 2) * (1 + i) / (static_cast<double>(i / 2 + 1) * (L - i - 1));
    R[0] = J[0];
    for (long i = 0; i < L2 && R[i] > epsn; ++i) R[i + 1] = R[i] * (L - 2 * i) / (L - i);
    C[0] = 2.0 * nl * bin(L - 1, L2);
    for (long i = 0; i < L2 - 1 && C[i] > epsn; ++i) C[i + 1] = C[i] * (L2 - i - 1) / (L2 + i + 1);
    start_timer();
    const int nb = 5 * (L + 1), lds = nb <= kMaxLdsBins;
    unsigned long long* d_hist;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_hist), sizeof(unsigned long long) * nb));
    CK(gpuMemset(d_hist, 0, sizeof(unsigned long long) * nb));
    const int per = L / c.s + (L % c.s > 0);
    const uint64_t stride = Counters::stride(n, per, 0);
    launch(kn.walk, kBlocks, kThreads, lds ? sizeof(unsigned) * nb : 0, g, ctr.take(stride), stride, n, c.r, c.s, c.L,
           d_hist, lds);
    std::vector<unsigned long long> h(nb);
    CK(gpuMemcpy(h.data(), d_hist, sizeof(unsigned long long) * nb, gpuMemcpyDeviceToHost));
    CK(gpuFree(d_hist));
    constexpr std::string_view names = "HMJRC";
    for (int k = 0; k < 5; ++k) {
        std::vector<unsigned long long> obs(h.begin() + k * (L + 1), h.begin() + (k + 1) * (L + 1));
        std::vector<double> prob(L + 1);
        for (long i = 0; i <= L; ++i) prob[i] = ex[k][i] / nl;
        params = std::format("n={} r={} s={} L={} {}", n, c.r, c.s, c.L, names[k]);
        report("walk", params, chi2(obs, prob, n));
    }
}

void Session::run(const PeriodsInStringsParams& sv) {
    std::string params;  // the parameters of the current statistic
    // PeriodsInStrings (N = 10, n = 5e8, s = 10): the correlations (the periods) of strings of s bits
    // against their populations among the 2^s strings, summed over N
    const int N = sv.N, sb = sv.s, r = sv.r;
    if (sb > 16) {
        // the classes of the correlations of TestU01 (in its order), found on GPU by a binary search of the
        // correlations
        const auto corr = correlations(sb);
        const int ncls = static_cast<int>(corr.size());
        std::vector<std::pair<uint32_t, int>> sorted;
        std::vector<double> prob;
        for (int i = 0; i < ncls; ++i) {
            sorted.push_back({corr[i].first, i});
            prob.push_back(std::ldexp(static_cast<double>(corr[i].second), -sb));
        }
        std::sort(sorted.begin(), sorted.end());
        std::vector<uint32_t> keys;
        std::vector<int> cl;
        for (const auto& [k, i] : sorted) {
            keys.push_back(k);
            cl.push_back(i);
        }
        uint32_t* d_keys;
        int* d_cls;
        CK(gpuMalloc(reinterpret_cast<void**>(&d_keys), sizeof(uint32_t) * ncls));
        CK(gpuMalloc(reinterpret_cast<void**>(&d_cls), sizeof(int) * ncls));
        CK(gpuMemcpy(d_keys, keys.data(), sizeof(uint32_t) * ncls, gpuMemcpyHostToDevice));
        CK(gpuMemcpy(d_cls, cl.data(), sizeof(int) * ncls, gpuMemcpyHostToDevice));
        const long long n = sv.n;
        start_timer();
        Chi2 all{0, 0};
        try {
            for (int rep = 0; rep < N; ++rep) {
                const Chi2 c =
                    chi2(histogram(kn, detail::Periods{r, sb, ncls, d_keys, d_cls}, g, ctr, n, ncls, 1, 0), prob, n);
                all.x += c.x;
                all.df += c.df;
            }
        } catch (...) {
            CK(gpuFree(d_keys));
            CK(gpuFree(d_cls));
            throw;
        }
        CK(gpuFree(d_keys));
        CK(gpuFree(d_cls));
        params = std::format("N={} n={} r={} s={}", N, n, r, sb);
        report("periods", params, all);
        return;
    }
    std::map<unsigned, int> cls;  // the correlation of every string -> its class
    std::vector<int> of(1 << sb);
    for (unsigned v = 0; v < (1u << sb); ++v) {
        unsigned gg = v, d = v, c = 1, lbit = sb - 1;
        for (int k = 1; k < sb; ++k) {
            gg &= ~(1u << lbit);
            d >>= 1;
            if (gg == d) c |= 1u << k;
            --lbit;
        }
        of[v] = static_cast<int>(cls.emplace(c, static_cast<int>(cls.size())).first->second);
    }
    std::vector<double> prob(cls.size(), 0.0);
    for (unsigned v = 0; v < (1u << sb); ++v) prob[of[v]] += 1.0 / (1 << sb);
    const long long n = sv.n;
    start_timer();
    Chi2 all{0, 0};
    for (int rep = 0; rep < N; ++rep) {
        const auto hs = histogram(kn, detail::Strip{r, sb}, g, ctr, n, 1 << sb, 1, 0);
        std::vector<unsigned long long> h(cls.size(), 0);
        for (unsigned v = 0; v < (1u << sb); ++v) h[of[v]] += hs[v];
        const Chi2 c = chi2(h, prob, n);
        all.x += c.x;
        all.df += c.df;
    }
    params = std::format("N={} n={} r={} s={}", N, n, r, sb);
    report("periods", params, all);
}

void Session::run(const SumCollectorParams& sv) {
    std::string params;  // the parameters of the current statistic
    // SumCollector (N = 1, n = 5e8, r = 0, g = 10): the number of values until their sum exceeds g, against
    // P(N = j + 1) = F_j(g) - F_{j+1}(g) of the Irwin-Hall distributions F (in long double), lumped at 50
    const int jmax = 50, g10 = sv.g;
    const auto ihcdf = [](int m, int x) {  // P(sum of m uniforms <= x) for an integer x <= m
        long double s = 0, c = 1, f = 1;
        for (int i = 2; i <= m; ++i) f *= i;
        for (int k = 0; k <= x; ++k) {
            s += (k & 1 ? -c : c) * std::pow(static_cast<long double>(x - k), static_cast<long double>(m));
            c = c * (m - k) / (k + 1);
        }
        return s / f;
    };
    std::vector<double> prob(jmax + 1, 0.0);
    double acc = 0;
    for (int j = g10; j < jmax; ++j) acc += prob[j] = static_cast<double>(ihcdf(j, g10) - ihcdf(j + 1, g10));
    prob[jmax] = std::max(0.0, 1 - acc);
    const long long n = sv.n;
    start_timer();
    const auto h =
        histogram(kn, detail::SumColl{sv.r, jmax, static_cast<double>(g10)}, g, ctr, n, jmax + 1, 21, 0.4 * 21);
    params = std::format("n={} r={} g={}", n, sv.r, g10);
    report("sumcoll", params, chi2(h, prob, n));
}

void Session::run(const Fourier3Params& sv) {
    std::string params;  // the parameters of the current statistic
    // Fourier3 (N = 1e5, k = 14, s = 3, r = 0 and 27): for each of N sequences of n = 2^14 bits (1 and -1)
    // from n / s + 1 values, the squares |F_i|^2 of its Fourier coefficients for i = 1..n/4, summed over
    // the N sequences; the sums divided by n have the mean N and the variance N (1 - 2 / n) (Erdmann), and
    // the AD test of the n / 4 standardized sums against the standard normal distribution
    const int k = sv.k, sb = sv.s, n = 1 << k, kall = n / sb + 1, r = sv.r;
    const long long N = sv.N;
    // the batch of the FFTs within a quarter of the budget (about 24 n bytes per sequence: its bits,
    // coefficients and the work buffer of rocFFT or cuFFT), a power of 2 in [64, 4096]
    long long batch = 64;
    while (batch < 4096 && static_cast<double>(batch) * 2 * 24 * n <= mem.budget / 4.0) batch *= 2;
    if (!mem.fft || mem.fft->n != n || mem.fft->batch != batch) {
        mem.fft.reset();
        mem.fft = std::make_unique<Fft>(n, batch);
    }
    Fft& ft = *mem.fft;
    start_timer();
    CK(gpuMemset(ft.b, 0, sizeof(double) * (n / 4 + 1)));
    const uint64_t start = ctr.take((N * kall + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    for (long long done = 0; done < N; done += batch) {
        const long long nb = std::min(batch, N - done);
        launch(kn.fourier_bits, kBlocks, kThreads, 0, g, start + static_cast<uint64_t>(done) * kall, nb, kall, n, r, sb,
               ft.a);
        ft.execute();
        launch(kn.fourier_acc, (n / 4 + 255) / 256, 256, 0, static_cast<const double*>(ft.f), nb, n, ft.b);
    }
    std::vector<double> b(n / 4 + 1), u(n / 4);
    CK(gpuMemcpy(b.data(), ft.b, sizeof(double) * b.size(), gpuMemcpyDeviceToHost));
    for (int i = 1; i <= n / 4; ++i) u[i - 1] = fdist_Normal2((b[i] / n - N) / std::sqrt(N * (1.0 - 2.0 / n)));
    const auto ad = anderson_darling(u);
    params = std::format("N={} n=2^{} r={} s={}", N, k, r, sb);
    report_ad("fourier", params, ad.first, ad.second);
}

void Session::run(const LinearCompParams& sv) {
    std::string params;  // the parameters of the current statistic
    // LinearComp (N = 1, n = 400020 bits, s = 1, r = 0 and 29): the linear complexity profile of n bits
    // (the s bits (x << r) >> (32 - s) of n / s values, the most significant first) by the Berlekamp-
    // Massey algorithm on the host: the number of its jumps against the normal distribution of the mean mu
    // and the standard deviation sigma of TestU01, and the sizes of the jumps against 2^-k (k < M0, the
    // last class lumped), a chi-square of M0 - 1 degrees of freedom. (The chi-square of the linear complexity,
    // for N > 20 in TestU01, is not computed.)
    const int sb = sv.s, r = sv.r;
    const long long K0 = sv.n / sb, n = K0 * sb;
    const int par = static_cast<int>(n & 1);
    const double tmp = n >= DBL_MAX_EXP ? 0.0 : std::pow(2.0, -static_cast<double>(n));
    const double mu = n / 4.0 + (4 + par) / 12.0 - tmp / 3.0;
    const double sigma =
        std::sqrt(n / 8.0 - (2 - par) / (9.0 - par) + n * tmp / 6.0 + (6 + par) * tmp / 18.0 - tmp * tmp / 9.0);
    const int M0 = static_cast<int>(std::log2(mu / kMinExpected));
    if (M0 < 2) throw TestFailure("linearcomp: too few bits");
    start_timer();
    // the bits of the sequence from the GPU, then the Berlekamp-Massey algorithm on the host (its time grows as n^2)
    const uint64_t start = ctr.take((K0 + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    uint32_t* d_out;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_out), sizeof(uint32_t) * K0));
    launch(kn.cp_outputs, kBlocks, kThreads, 0, g, start, K0, d_out);
    std::vector<uint32_t> x(K0);
    CK(gpuMemcpy(x.data(), d_out, sizeof(uint32_t) * K0, gpuMemcpyDeviceToHost));
    CK(gpuFree(d_out));
    std::vector<uint8_t> bits(n);
    for (long long i = 0; i < K0; ++i) {
        const uint32_t v = (x[i] << r) >> (32 - sb);
        for (int j = 0; j < sb; ++j) bits[i * sb + j] = (v >> (sb - 1 - j)) & 1;
    }
    long L = 0, numj = 0;
    std::vector<long> cnt;
    berlekamp_massey(bits, M0, L, numj, cnt);
    double sizes = 0;
    for (int k = 1; k <= M0; ++k) {
        const double e = numj / std::ldexp(1.0, k < M0 ? k : M0 - 1);
        sizes += (cnt[k] - e) * (cnt[k] - e) / e;
    }
    params = std::format("N=1 n={} r={} s={} jumps", n, r, sb);
    report_normal("lincomp", params, (numj - mu) / sigma);
    params = std::format("N=1 n={} r={} s={} sizes", n, r, sb);
    report("lincomp", params, Chi2{sizes, M0 - 1});
}

void Session::run(const MatrixRankParams& c) {
    std::string params;  // the parameters of the current statistic
    // MatrixRank (as BigCrush: N = 10, n = 1e6 matrices of 30 x 30 with s = 5, r = 0 and 25; N = 1, n = 5000 of
    // 1000 x 1000 with s = 4, r = 0 and 26; N = 1, n = 80 of 5000 x 5000, r = 15 with s = 15 and r = 0 with
    // s = 30): the ranks over GF(2) against their probabilities (TestU01, in log2), the chi-square summed
    // over N. The small matrices are made from the counters of every thread; the large ones in global memory
    // (a block each, batched within the memory budget) from consecutive values.
    const long long n = c.n;
    const int mkl = std::min(c.L, c.k), vpr = c.k / c.s + (c.k % c.s > 0);
    // the expected numbers of the ranks, by the operations of TestU01 (num_Log2(x) = log(x) / ln 2, pow)
    const auto log2_ = [](double x) { return 1.44269504088896340737 * std::log(x); };
    std::vector<double> nbexp(mkl + 1);
    double t2 = log2_(static_cast<double>(n)) - c.L * c.k;
    nbexp[0] = std::pow(2.0, t2);
    for (int j = 1; j <= mkl; ++j) {
        t2 += c.L + c.k - 2 * j + 1 + log2_(1.0 - std::pow(2.0, -static_cast<double>(c.L - j + 1))) +
              log2_(1.0 - std::pow(2.0, -static_cast<double>(c.k - j + 1))) -
              log2_(1.0 - std::pow(2.0, -static_cast<double>(j)));
        nbexp[j] = std::pow(2.0, t2);
    }
    start_timer();
    Chi2 all{0, 0};
    std::vector<double> xs;
    for (int rep = 0; rep < c.N; ++rep) {
        std::vector<unsigned long long> h(mkl + 1, 0);
        if (c.L <= 32 && c.k <= 32) {
            h = histogram(kn, detail::MatRank{c.r, c.s, c.L, c.k}, g, ctr, n, mkl + 1, static_cast<double>(c.L) * vpr,
                          0);
        } else {
            const int W = (c.k + 63) / 64;
            const long long per = static_cast<long long>(c.L) * W;  // words per matrix
            const long long batch =
                std::max<long long>(1, std::min<long long>(n, static_cast<long long>(mem.budget / 2 / 8 / per)));
            const uint64_t start =
                ctr.take((n * c.L * vpr + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
            unsigned long long* d_m;
            int* d_rank;
            CK(gpuMalloc(reinterpret_cast<void**>(&d_m), sizeof(unsigned long long) * per * batch));
            CK(gpuMalloc(reinterpret_cast<void**>(&d_rank), sizeof(int) * batch));
            std::vector<int> rk(batch);
            for (long long m0 = 0; m0 < n; m0 += batch) {
                const long long nb = std::min(batch, n - m0);
                launch(kn.mat_fill, kBlocks, kThreads, 0, g, start + static_cast<uint64_t>(m0 * c.L * vpr), nb * c.L,
                       c.r, c.s, c.k, W, d_m);
                launch(kn.mat_rank, static_cast<unsigned>(nb), kThreads, 0, d_m, c.L, c.k, W, d_rank);
                CK(gpuMemcpy(rk.data(), d_rank, sizeof(int) * nb, gpuMemcpyDeviceToHost));
                for (long long i = 0; i < nb; ++i) ++h[rk[i]];
            }
            CK(gpuFree(d_m));
            CK(gpuFree(d_rank));
        }
        Chi2 x{0, 0};
        try {
            x = chi2_gofs(h, nbexp);
        } catch (const TestFailure&) {  // too few matrices for a class (a small scale): no statistic, as TestU01
        }
        xs.push_back(x.x);
        all.df += x.df;
    }
    params = std::format("N={} n={} r={} s={} L={} k={}", c.N, n, c.r, c.s, c.L, c.k);
    all.x = sum_stat(xs);
    if (all.df >= 1) report("matrank", params, all);  // (else too few matrices for two classes)
}

void Session::run(const AppearanceSpacingsParams& sv) {
    std::string params;  // the parameters of the current statistic
    // AppearanceSpacings (N = 1, Q = 1e7, K = 1e9, s = 3, L = 15, r = 0 and 27): the blocks of L bits, and for each
    // of the K blocks after the Q of the initialization, log of the distance to the most recent occurrence of the
    // same block (from 0 for a block not seen yet); the sum against the mean and the variance of Maurer, with the
    // correction of Coron and Naccache (as TestU01). The keys (block, index) are sorted on GPU (by the parts of
    // their top bits, i.e. of the blocks, beyond the memory budget), so that the occurrences of a block are in
    // order; the terms are summed on GPU.
    static const double E[17] = {0,          0.73264948, 1.53743829, 2.40160681, 3.31122472, 4.25342659,
                                 5.21770525, 6.19625065, 7.18366555, 8.17642476, 9.17232431, 10.1700323,
                                 11.1687649, 12.1680703, 13.1676926, 14.1674884, 15.1673788};
    static const double KV[17] = {0,       0.68977, 1.33774, 1.90133, 2.35774, 2.70455, 2.95403, 3.12539, 3.23866,
                                  3.31120, 3.35646, 3.38409, 3.40065, 3.41043, 3.41614, 3.41943, 3.42130};
    static const double dCor[17] = {0,         0,         0,         0.2732725, 0.3045101, 0.3296587,
                                    0.3489769, 0.3631815, 0.3732189, 0.3800637, 0.3845867, 0.3874942,
                                    0.3893189, 0.3904405, 0.3911178, 0.3915202, 0.3917561};
    static const double eCor[17] = {0,         0,         0,         0.4890883, 0.4435381, 0.4137196,
                                    0.3941338, 0.3813210, 0.3730195, 0.3677118, 0.3643695, 0.3622979,
                                    0.3610336, 0.3602731, 0.3598216, 0.3595571, 0.3594040};
    const int sb = sv.s, L = sv.L, vpb = L / sb + (L % sb > 0), ibits = 64 - L, r = sv.r;
    const long long Q = sv.Q, K = sv.K, n = Q + K;
    // (as CalcSigma of TestU01: no correction for L < 3)
    const double sigma =
        L < 3 ? std::sqrt(KV[L] / K) : std::sqrt((dCor[L] + eCor[L] * std::ldexp(1.0, L) / K) * KV[L] / K);
    start_timer();
    // the values: vpb per block, or one per s / L blocks for s > L (as TestU01)
    const long long nvals = sb > L ? (n + sb / L - 1) / (sb / L) : n * vpb;
    const uint64_t base = ctr.take((nvals + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    double somme = 0;
    sorted_parts(
        kn, mem, n, 64,
        [&](const Sink& sk) { launch(kn.appear, kBlocks, kThreads, 0, g, base, n, r, sb, L, ibits, sk); },
        [&](unsigned long long* a, long long c) { somme += appear_terms_sum(a, c, ibits, Q); });
    params = std::format("N=1 Q={} K={} r={} s={} L={}", Q, K, r, sb, L);
    report_normal("appear", params, (somme * (1.0 / (M_LN2 * K)) - E[L]) / sigma);
}

void Session::run(const LempelZivParams& sv) {
    std::string params;  // the parameters of the current statistic
    // LempelZiv (N = 10, n = 2^27 bits, r = 0 with s = 30, and r = 15 with s = 15): the number of the words of
    // the LZ78 parsing of every sequence (on the host; the values made on GPU), against the empirical mean
    // and standard deviation of TestU01, summed over the N sequences. The tables of TestU01 end at 2^28 bits,
    // so the scale multiplies N.
    static const double LZMu[29] = {0,       0,        0,        4.44,     7.64,     12.5,    20.8,    34.8,
                                    58.9,    101.1,    176.0,    310.0,    551.9,    992.3,   1799.,   3286.2,
                                    6041.5,  11171.5,  20761.8,  38760.4,  72654.,   136677., 257949., 488257.,
                                    926658., 1762965., 3361490., 6422497., 12293930.};
    static const double LZSigma[29] = {0,    0,    0,    0.49, 0.51, 0.62, 0.75,   0.78,   0.86,  0.94,
                                       1.03, 1.19, 1.43, 1.68, 2.09, 2.46, 3.36,   4.2,    5.4,   6.8,
                                       9.1,  10.9, 14.7, 19.1, 25.2, 33.5, 44.546, 58.194, 75.513};
    const int t = sv.k, r = sv.r, sb = sv.s;
    const long long nbits = 1LL << t, N = sv.N;
    const long long nv = (nbits + sb - 1) / sb;
    start_timer();
    const uint64_t start = ctr.take((N * nv + Counters::kThreadsPerLaunch - 1) / Counters::kThreadsPerLaunch);
    uint32_t* d_out;
    CK(gpuMalloc(reinterpret_cast<void**>(&d_out), sizeof(uint32_t) * nv));
    std::vector<uint32_t> x(nv);
    std::vector<double> zs;
    for (long long q = 0; q < N; ++q) {
        launch(kn.cp_outputs, kBlocks, kThreads, 0, g, start + static_cast<uint64_t>(q * nv), nv, d_out);
        CK(gpuMemcpy(x.data(), d_out, sizeof(uint32_t) * nv, gpuMemcpyDeviceToHost));
        zs.push_back((lz78(x, nbits, r, sb) - LZMu[t]) / LZSigma[t]);
    }
    CK(gpuFree(d_out));
    params = std::format("N={} n=2^{} r={} s={}", N, t, r, sb);
    report_normal("lempelziv", params, sum_stat(zs) / std::sqrt(static_cast<double>(N)));
}

}  // namespace

std::string format(const Result& r) {
    const char* mk = r.p < 0.001 || r.p > 0.999 ? "  *****" : "";
    const std::string &t = r.test, &q = r.params;
    switch (r.kind) {
        case Stat::kChiSquare:
            return std::format("{:<7} {:<34} chi2={:<12.6g} df={:<8} p={:<9.3g}{}  ({:.1f}s)", t, q, r.stat, r.df, r.p,
                               mk, r.seconds);
        case Stat::kPoisson:
            return std::format("{:<7} {:<34} coll={:<11} mean={:<9.6g} p={:<9.3g}{}  ({:.1f}s)", t, q,
                               static_cast<long long>(r.stat), r.mean, r.p, mk, r.seconds);
        case Stat::kNormal:
            return std::format("{:<7} {:<34} z={:<14.6g} p={:<9.3g}{}  ({:.1f}s)", t, q, r.stat, r.p, mk, r.seconds);
        case Stat::kAndersonDarling:
            return std::format("{:<7} {:<34} AD={:<13.6g} p={:<9.3g}{}  ({:.1f}s)", t, q, r.stat, r.p, mk, r.seconds);
        case Stat::kClosePairs:
            return std::format("{:<7} {:<34} stat={:<12.6g} p={:<9.3g}{}  ({:.1f}s)", t, q, r.stat, r.p, mk, r.seconds);
        case Stat::kDiscrete:
            return std::format("{:<7} {:<34} p={:<9.3g}{}", t, q, r.p, mk);
    }
    return {};
}

// the device memory of the tests on points and of ClosePairs, allocated for the largest scale so far
struct Battery::Impl {
    Mem mem;
};

Battery::Battery() : impl_(std::make_unique<Impl>()) {}
Battery::~Battery() = default;

// Run the instances of the tests on the sequence of the generator and the parameters g. Every test and replication
// takes the next range of positions.
Summary Battery::run(const Generator& gen, const Params& g, const std::vector<TestParams>& tests, const Options& o) {
    for (const TestParams& t : tests) validate(t);
    Mem& mem = impl_->mem;
    if (o.memory != mem.budget) {  // the memory of another budget
        mem.keys.release();
        mem.cp.reset();
        mem.fft.reset();
        mem.budget = o.memory;
    }
    Session s(gen.impl(), mem, g, o);
    for (const TestParams& t : tests) {
        std::visit([&](const auto& p) { s.run(p); }, t);
        if (s.stopped()) break;
    }
    return s.sum;
}

Summary Battery::run(const Generator& gen, const Params& g, const Options& o) {
    return run(gen, g, select_tests(suite_tests(o.suite, o.scale), o.tests), o);
}

}  // namespace testu01_gpu
