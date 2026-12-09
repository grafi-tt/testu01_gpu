// SPDX-License-Identifier: Apache-2.0
//
// The instances of the tests of testu01_gpu: a struct of the parameters per test function of TestU01 (an instance, as a
// line of bbattery.c: the sample sizes already scaled), TestParams of any of them, and the lists of the instances of
// the batteries SmallCrush, Crush and BigCrush. Battery::run runs a list of instances in its order.
//
//   auto tests = testu01_gpu::suite_tests(testu01_gpu::Suite::kCrush);   // the instances of Crush
//   tests.push_back(testu01_gpu::PokerParams{100000000, 0, 64, 64});   // n, r, d, k
//   battery.run(gen, params, tests, o);
//
// Every struct has the name of its test (static name, as in kAllTests). The tests of a single statistic (N = 1 in
// TestU01, without a member N) take no replications. See README.md for the tests and their differences from TestU01.
//
// An instance is written as a line of text, its name and its parameters as key=value (to_string, parse_test), e.g.
// "poker n=400000 r=24 d=64 k=64", as the results show it: the keys are those of TestU01, and the members lg_x are
// written x=2^lg_x (beta=2^-lg_beta), e.g. "collision N=30 n=20000000 r=0 d=2^21 t=2"; a bool is 0 or 1.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace testu01_gpu {

// the names of all the tests, comma-separated, in the order the batteries run them
extern const char kAllTests[];

// sknuth_SimpPoker (N = 1): the number of distinct values among k values in [0, d)
struct PokerParams {
    static constexpr std::string_view name = "poker";
    long long n;
    int r, d, k;
};

// sknuth_CouponCollector (N = 1): the number of values in [0, d) until all of them appear
struct CouponParams {
    static constexpr std::string_view name = "coupon";
    long long n;
    int r, d;
};

// sknuth_Gap (N = 1, alpha = 0, beta = 2^-lg_beta): the gaps between the values in [alpha, beta)
struct GapParams {
    static constexpr std::string_view name = "gap";
    long long n;
    int r, lg_beta;
};

// sknuth_MaxOft (r = 0): the maximum of t values in [0, d), and its Anderson-Darling test
struct MaxOftParams {
    static constexpr std::string_view name = "maxoft";
    int N;
    long long n;
    int d, t;
};

// smarsa_CollisionOver (d = 2^lg_d): the collisions of n overlapping points of t values in d^t cells
struct CollisionOverParams {
    static constexpr std::string_view name = "collision";
    int N;
    long long n;
    int r, lg_d, t;
};

// sknuth_Collision (d = 2^lg_d): the collisions of n non-overlapping points of t values in d^t cells
struct CollisionParams {
    static constexpr std::string_view name = "kcollision";
    int N;
    long long n;
    int r, lg_d, t;
};

// smarsa_BirthdaySpacings (d = 2^lg_d, p = 1): the collisions of the spacings of n points of t values in d^t cells
struct BirthdaySpacingsParams {
    static constexpr std::string_view name = "birthday";
    int N;
    long long n;
    int r, lg_d, t;
};

// snpair_ClosePairs (r = 0, p = 0, m = 30): the close pairs of n points in the torus [0, 1)^t; mNP2S is reported if
// np2s (not by Crush for t = 2, as bbattery.c)
struct ClosePairsParams {
    static constexpr std::string_view name = "closepairs";
    int N;
    long long n;
    int t;
    bool np2s = true;
};

// snpair_ClosePairsBitMatch: the largest number of equal leading bits of the closest pair of n points of k values
struct ClosePairsBitMatchParams {
    static constexpr std::string_view name = "cpbitmatch";
    int N;
    long long n;
    int r, k;
};

// sknuth_Permutation (N = 1): the orders of t values among the t! permutations
struct PermutationParams {
    static constexpr std::string_view name = "permutation";
    long long n;
    int r, t;
};

// sknuth_Run: the lengths of the runs up (or down) of n values
struct RunParams {
    static constexpr std::string_view name = "run";
    int N;
    long long n;
    int r;
    bool up;
};

// smarsa_SerialOver (N = 1, d = 2^lg_d): the overlapping t-tuples of n values in d^t cells
struct SerialOverParams {
    static constexpr std::string_view name = "serial";
    long long n;
    int r, lg_d, t;
};

// sknuth_CollisionPermut: the collisions of the orders of n points of t values among the t! cells
struct CollisionPermutParams {
    static constexpr std::string_view name = "collpermut";
    int N;
    long long n;
    int r, t;
};

// svaria_WeightDistrib (N = 1, alpha = 0, beta = 2^-lg_beta): the number of the k values in [alpha, beta)
struct WeightDistribParams {
    static constexpr std::string_view name = "weight";
    long long n;
    int r, k, lg_beta;
};

// smarsa_Savir2 (m = 2^lg_m)
struct Savir2Params {
    static constexpr std::string_view name = "savir2";
    int N;
    long long n;
    int r, lg_m, t;
};

// smarsa_GCD: the gcd of pairs of s-bit values
struct GcdParams {
    static constexpr std::string_view name = "gcd";
    int N;
    long long n;
    int r, s;
};

// sstring_HammingWeight2: the weights of the blocks of L bits of n bits (s bits per value)
struct HammingWeight2Params {
    static constexpr std::string_view name = "hamweight";
    int N;
    long long n;
    int r, s, L;
};

// sstring_HammingCorr (N = 1): the correlation of the weights of consecutive blocks of L bits
struct HammingCorrParams {
    static constexpr std::string_view name = "hamcorr";
    long long n;
    int r, s, L;
};

// sstring_HammingIndep (d = 0): the pairs of the weights of non-overlapping pairs of blocks of L bits
struct HammingIndepParams {
    static constexpr std::string_view name = "hamindep";
    int N;
    long long n;
    int r, s, L;
};

// sstring_Run (N = 1): the runs of the bits, for n runs
struct BitRunParams {
    static constexpr std::string_view name = "bitrun";
    long long n;
    int r, s;
};

// sstring_LongestHeadRun (N = 1): the longest run of 1s in n blocks of L bits
struct LongestHeadRunParams {
    static constexpr std::string_view name = "longhead";
    long long n;
    int r, s;
    long long L;
};

// sstring_AutoCor: the differing bits at the distance d of n bits
struct AutoCorParams {
    static constexpr std::string_view name = "autocor";
    int N;
    long long n;
    int r, s, d;
};

// svaria_SampleCorr (N = 1, r = 0): the correlation of the values at the distance k
struct SampleCorrParams {
    static constexpr std::string_view name = "samplecorr";
    long long n;
    int k;
};

// svaria_SampleProd (r = 0): the products of t values
struct SampleProdParams {
    static constexpr std::string_view name = "sampleprod";
    int N;
    long long n;
    int t;
};

// svaria_SampleMean: the N sums of n values
struct SampleMeanParams {
    static constexpr std::string_view name = "samplemean";
    long long N;
    int n, r;
};

// swalk_RandomWalk1 (N = 1, L0 = L1 = L): the statistics H, M, J, R and C of n walks of L steps
struct RandomWalk1Params {
    static constexpr std::string_view name = "walk";
    long long n;
    int r, s, L;
};

// sstring_PeriodsInStrings: the correlations (the periods) of strings of s bits
struct PeriodsInStringsParams {
    static constexpr std::string_view name = "periods";
    int N;
    long long n;
    int r, s;
};

// svaria_SumCollector (N = 1): the number of values until their sum exceeds g
struct SumCollectorParams {
    static constexpr std::string_view name = "sumcoll";
    long long n;
    int r, g;
};

// sspectral_Fourier3: the Fourier coefficients of N sequences of n = 2^lg_n bits
struct Fourier3Params {
    static constexpr std::string_view name = "fourier";
    long long N;
    int lg_n, r, s;
};

// scomp_LinearComp (N = 1): the linear complexity profile of n bits (the jumps and their sizes)
struct LinearCompParams {
    static constexpr std::string_view name = "linearcomp";
    long long n;
    int r, s;
};

// smarsa_MatrixRank: the ranks of n matrices of L x k bits
struct MatrixRankParams {
    static constexpr std::string_view name = "matrixrank";
    int N;
    long long n;
    int r, s, L, k;
};

// svaria_AppearanceSpacings (N = 1): the spacings of the blocks of L bits, K after the Q of the initialization
struct AppearanceSpacingsParams {
    static constexpr std::string_view name = "appearance";
    long long Q, K;
    int r, s, L;
};

// scomp_LempelZiv: the words of the LZ78 parsing of N sequences of n = 2^lg_n bits (n <= 2^28, the tables of TestU01)
struct LempelZivParams {
    static constexpr std::string_view name = "lempelziv";
    int N, lg_n, r, s;
};

// an instance of a test
using TestParams =
    std::variant<PokerParams, CouponParams, GapParams, MaxOftParams, CollisionOverParams, CollisionParams,
                 BirthdaySpacingsParams, ClosePairsParams, ClosePairsBitMatchParams, PermutationParams, RunParams,
                 SerialOverParams, CollisionPermutParams, WeightDistribParams, Savir2Params, GcdParams,
                 HammingWeight2Params, HammingCorrParams, HammingIndepParams, BitRunParams, LongestHeadRunParams,
                 AutoCorParams, SampleCorrParams, SampleProdParams, SampleMeanParams, RandomWalk1Params,
                 PeriodsInStringsParams, SumCollectorParams, Fourier3Params, LinearCompParams, MatrixRankParams,
                 AppearanceSpacingsParams, LempelZivParams>;

// the name of the test of an instance (as in kAllTests)
inline std::string_view test_name(const TestParams& t) {
    return std::visit([](const auto& p) { return p.name; }, t);
}

// the batteries of TestU01
enum class Suite { kSmallCrush, kCrush, kBigCrush };

// The instances of a battery, in the order they run (that of kAllTests, the instances of a test in the order of
// bbattery.c). scale multiplies their sample sizes: n, the number of matrices of MatrixRank, K of AppearanceSpacings,
// and N of SampleMean, Fourier3 and LempelZiv (whose sequences have a fixed length).
std::vector<TestParams> suite_tests(Suite suite, double scale = 1);

// the instances of the tests named in names (comma-separated, as in kAllTests), in their order in tests
std::vector<TestParams> select_tests(const std::vector<TestParams>& tests, std::string_view names);

// The line of an instance: its name and its parameters, e.g. "poker n=400000 r=24 d=64 k=64".
std::string to_string(const TestParams& t);

// The instance of a line of to_string. Every parameter is given once (but np2s of ClosePairs, 1 if not), in any
// order; d=2^k may also be written as the number (d=256), and a number as 2^k or 1e6. Throws std::invalid_argument for
// a malformed line, or one that validate rejects.
TestParams parse_test(std::string_view line);

// The instances of the lines of a text (e.g. a file), one per line; the blank lines and those starting with # are
// skipped. The errors give the number of the line.
std::vector<TestParams> parse_tests(std::string_view text);

// Throws std::invalid_argument for the parameters of an instance outside the range its test supports (e.g. d > 64 of
// SimpPoker, s > 32 or r + s > 32 of the tests taking s bits of an output). Battery::run checks every instance first.
void validate(const TestParams& t);

}  // namespace testu01_gpu
