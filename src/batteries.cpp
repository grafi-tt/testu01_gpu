// SPDX-License-Identifier: Apache-2.0
//
// The instances of the tests in the batteries SmallCrush, Crush and BigCrush of TestU01 (bbattery.c), the selection of
// the tests by their names, and the checks of the parameters.
#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>

#include "testu01_gpu.hpp"

namespace testu01_gpu {

const char kAllTests[] =
    "poker,coupon,gap,maxoft,collision,kcollision,birthday,closepairs,cpbitmatch,permutation,run,serial,collpermut,"
    "weight,savir2,gcd,hamweight,hamcorr,"
    "hamindep,bitrun,longhead,autocor,samplecorr,sampleprod,samplemean,walk,periods,sumcoll,fourier,linearcomp,"
    "matrixrank,appearance,lempelziv";

namespace {

// the instances of a battery, grouped by the test in the order of kAllTests: the sample sizes of bbattery.c are given
// unscaled to s, which scales them
struct Scale {
    double scale;
    long long operator()(double n) const { return static_cast<long long>(n * scale); }
    long long at_least_1(double n) const { return std::max<long long>((*this)(n), 1); }
    // a number of sequences of a fixed length, rounded and at least 1
    int count(int N) const { return static_cast<int>(std::max<long long>(1, std::llround(N * scale))); }
};

std::vector<TestParams> small_crush(const Scale& s) {
    return {
        PokerParams{s(4e5), 24, 64, 64},
        CouponParams{s(5e5), 26, 16},
        GapParams{s(2e5), 22, 8},
        MaxOftParams{1, s(2e6), 100000, 6},
        CollisionParams{1, s(5e6), 0, 16, 2},
        BirthdaySpacingsParams{1, s(5e6), 0, 30, 2},
        WeightDistribParams{s(2e5), 27, 256, 3},
        HammingIndepParams{1, s(5e5), 20, 10, 300},
        RandomWalk1Params{s(1e6), 0, 30, 150},
        MatrixRankParams{1, s.at_least_1(2e4), 20, 10, 60, 60},
    };
}

std::vector<TestParams> crush(const Scale& s) {
    return {
        PokerParams{s(4e7), 0, 16, 16},
        PokerParams{s(4e7), 26, 16, 16},
        PokerParams{s(1e7), 0, 64, 64},
        PokerParams{s(1e7), 24, 64, 64},
        CouponParams{s(4e7), 0, 4},
        CouponParams{s(4e7), 28, 4},
        CouponParams{s(1e7), 0, 16},
        CouponParams{s(1e7), 26, 16},
        GapParams{s(1e8), 0, 3},
        GapParams{s(1e8), 27, 3},
        GapParams{s(5e6), 0, 8},
        GapParams{s(5e6), 22, 8},
        MaxOftParams{10, s(1e7), 100000, 5},
        MaxOftParams{5, s(1e7), 100000, 10},
        MaxOftParams{1, s(1e7), 100000, 20},
        MaxOftParams{1, s(1e7), 100000, 30},
        CollisionOverParams{10, s(1e7), 0, 20, 2},
        CollisionOverParams{10, s(1e7), 10, 20, 2},
        CollisionOverParams{10, s(1e7), 0, 10, 4},
        CollisionOverParams{10, s(1e7), 20, 10, 4},
        CollisionOverParams{10, s(1e7), 0, 5, 8},
        CollisionOverParams{10, s(1e7), 25, 5, 8},
        CollisionOverParams{10, s(1e7), 0, 2, 20},
        CollisionOverParams{10, s(1e7), 28, 2, 20},
        BirthdaySpacingsParams{5, s(2e7), 0, 31, 2},
        BirthdaySpacingsParams{5, s(2e7), 0, 21, 3},
        BirthdaySpacingsParams{5, s(2e7), 0, 16, 4},
        BirthdaySpacingsParams{3, s(2e7), 0, 9, 7},
        BirthdaySpacingsParams{3, s(2e7), 7, 9, 7},
        BirthdaySpacingsParams{3, s(2e7), 14, 8, 8},
        BirthdaySpacingsParams{3, s(2e7), 22, 8, 8},
        ClosePairsParams{10, s(2e6), 2, false},
        ClosePairsParams{10, s(2e6), 3},
        ClosePairsParams{5, s(2e6), 7},
        ClosePairsBitMatchParams{4, s(4e6), 0, 2},
        ClosePairsBitMatchParams{2, s(4e6), 0, 4},
        PermutationParams{s(5e7), 0, 10},
        PermutationParams{s(5e7), 15, 10},
        RunParams{1, s(5e8), 0, true},
        RunParams{1, s(5e8), 15, false},
        SerialOverParams{s(5e8), 0, 12, 2},
        SerialOverParams{s(3e8), 0, 6, 4},
        CollisionPermutParams{5, s(1e7), 0, 13},
        CollisionPermutParams{5, s(1e7), 15, 13},
        WeightDistribParams{s(2e6), 0, 256, 3},
        WeightDistribParams{s(2e6), 8, 256, 3},
        WeightDistribParams{s(2e6), 16, 256, 3},
        WeightDistribParams{s(2e6), 24, 256, 3},
        Savir2Params{1, s(2e7), 0, 20, 30},
        GcdParams{1, s(1e8), 0, 30},
        GcdParams{1, s(4e7), 10, 20},
        HammingWeight2Params{100, s(1e8), 0, 30, 1000000},
        HammingWeight2Params{30, s(1e8), 20, 10, 1000000},
        HammingCorrParams{s(5e8), 0, 30, 30},
        HammingCorrParams{s(5e7), 0, 30, 300},
        HammingCorrParams{s(1e7), 0, 30, 1200},
        HammingIndepParams{1, s(3e8), 0, 30, 30},
        HammingIndepParams{1, s(1e8), 20, 10, 30},
        HammingIndepParams{1, s(3e7), 0, 30, 300},
        HammingIndepParams{1, s(1e7), 20, 10, 300},
        HammingIndepParams{1, s(1e7), 0, 30, 1200},
        HammingIndepParams{1, s(1e6), 20, 10, 1200},
        BitRunParams{s(1e9), 0, 30},
        BitRunParams{s(1e9), 20, 10},
        LongestHeadRunParams{s(1000), 0, 30, 10000020},
        LongestHeadRunParams{s(300), 20, 10, 10000020},
        AutoCorParams{10, s(1e9 + 30), 0, 30, 1},
        AutoCorParams{5, s(1e9 + 1), 20, 10, 1},
        AutoCorParams{10, s(1e9 + 31), 0, 30, 30},
        AutoCorParams{5, s(1e9 + 11), 20, 10, 10},
        SampleCorrParams{s(5e8), 1},
        SampleProdParams{1, s(1e7), 10},
        SampleProdParams{1, s(1e7), 30},
        SampleMeanParams{s(1e7), 20, 0},
        RandomWalk1Params{s(5e7), 0, 30, 90},
        RandomWalk1Params{s(1e7), 20, 10, 90},
        RandomWalk1Params{s(5e6), 0, 30, 1000},
        RandomWalk1Params{s(1e6), 20, 10, 1000},
        RandomWalk1Params{s(5e5), 0, 30, 10000},
        RandomWalk1Params{s(1e5), 20, 10, 10000},
        PeriodsInStringsParams{1, s(3e8), 0, 30},
        PeriodsInStringsParams{1, s(3e8), 15, 15},
        SumCollectorParams{s(2e7), 0, 10},
        Fourier3Params{s(5e4), 14, 0, 30},
        Fourier3Params{s(5e4), 14, 20, 10},
        LinearCompParams{s(120000), 0, 1},
        LinearCompParams{s(120000), 29, 1},
        MatrixRankParams{1, s.at_least_1(1e6), 0, 30, 60, 60},
        MatrixRankParams{1, s.at_least_1(1e6), 20, 10, 60, 60},
        MatrixRankParams{1, s.at_least_1(5e4), 0, 30, 300, 300},
        MatrixRankParams{1, s.at_least_1(5e4), 20, 10, 300, 300},
        MatrixRankParams{1, s.at_least_1(2e3), 0, 30, 1200, 1200},
        MatrixRankParams{1, s.at_least_1(2e3), 20, 10, 1200, 1200},
        AppearanceSpacingsParams{10000000, s.at_least_1(4e8), 0, 30, 15},
        AppearanceSpacingsParams{10000000, s.at_least_1(1e8), 20, 10, 15},
        LempelZivParams{s.count(10), 25, 0, 30},
    };
}

std::vector<TestParams> big_crush(const Scale& s) {
    return {
        PokerParams{s(4e8), 0, 8, 8},
        PokerParams{s(4e8), 27, 8, 8},
        PokerParams{s(1e8), 0, 32, 32},
        PokerParams{s(1e8), 25, 32, 32},
        CouponParams{s(2e8), 0, 8},
        CouponParams{s(2e8), 10, 8},
        CouponParams{s(2e8), 20, 8},
        CouponParams{s(2e8), 27, 8},
        GapParams{s(5e8), 0, 4},
        GapParams{s(3e8), 25, 5},
        GapParams{s(1e8), 0, 7},
        GapParams{s(1e7), 20, 10},
        MaxOftParams{40, s(1e7), 100000, 8},
        MaxOftParams{30, s(1e7), 100000, 16},
        MaxOftParams{20, s(1e7), 100000, 24},
        MaxOftParams{20, s(1e7), 100000, 32},
        CollisionOverParams{30, s(2e7), 0, 21, 2},
        CollisionOverParams{30, s(2e7), 9, 21, 2},
        CollisionOverParams{30, s(2e7), 0, 14, 3},
        CollisionOverParams{30, s(2e7), 16, 14, 3},
        CollisionOverParams{30, s(2e7), 0, 6, 7},
        CollisionOverParams{30, s(2e7), 24, 6, 7},
        CollisionOverParams{30, s(2e7), 0, 3, 14},
        CollisionOverParams{30, s(2e7), 27, 3, 14},
        CollisionOverParams{30, s(2e7), 0, 2, 21},
        CollisionOverParams{30, s(2e7), 28, 2, 21},
        BirthdaySpacingsParams{100, s(1e7), 0, 31, 2},
        BirthdaySpacingsParams{20, s(2e7), 0, 21, 3},
        BirthdaySpacingsParams{20, s(3e7), 14, 16, 4},
        BirthdaySpacingsParams{20, s(2e7), 0, 9, 7},
        BirthdaySpacingsParams{20, s(2e7), 7, 9, 7},
        BirthdaySpacingsParams{20, s(3e7), 14, 8, 8},
        BirthdaySpacingsParams{20, s(3e7), 22, 8, 8},
        BirthdaySpacingsParams{20, s(3e7), 0, 4, 16},
        BirthdaySpacingsParams{20, s(3e7), 26, 4, 16},
        ClosePairsParams{30, s(6e6), 3},
        ClosePairsParams{20, s(4e6), 5},
        ClosePairsParams{10, s(3e6), 9},
        ClosePairsParams{5, s(2e6), 16},
        PermutationParams{s(1e9), 5, 3},
        PermutationParams{s(1e9), 5, 5},
        PermutationParams{s(5e8), 5, 7},
        PermutationParams{s(5e8), 10, 10},
        RunParams{5, s(1e9), 0, false},
        RunParams{10, s(1e9), 15, true},
        SerialOverParams{s(1e9), 0, 8, 3},
        SerialOverParams{s(1e9), 22, 8, 3},
        CollisionPermutParams{20, s(2e7), 0, 14},
        CollisionPermutParams{20, s(2e7), 10, 14},
        WeightDistribParams{s(2e7), 0, 256, 2},
        WeightDistribParams{s(2e7), 20, 256, 2},
        WeightDistribParams{s(2e7), 28, 256, 2},
        WeightDistribParams{s(2e7), 0, 256, 4},
        WeightDistribParams{s(2e7), 10, 256, 4},
        WeightDistribParams{s(2e7), 26, 256, 4},
        Savir2Params{10, s(1e7), 10, 20, 30},
        GcdParams{10, s(5e7), 0, 30},
        HammingWeight2Params{10, s(1e9), 0, 3, 1000000},
        HammingWeight2Params{10, s(1e9), 27, 3, 1000000},
        HammingCorrParams{s(1e9), 10, 10, 30},
        HammingCorrParams{s(1e8), 10, 10, 300},
        HammingCorrParams{s(1e8), 10, 10, 1200},
        HammingIndepParams{10, s(3e7), 0, 3, 30},
        HammingIndepParams{10, s(3e7), 27, 3, 30},
        HammingIndepParams{1, s(3e7), 0, 4, 300},
        HammingIndepParams{1, s(3e7), 26, 4, 300},
        HammingIndepParams{1, s(1e7), 0, 5, 1200},
        HammingIndepParams{1, s(1e7), 25, 5, 1200},
        BitRunParams{s(2e9), 0, 3},
        BitRunParams{s(2e9), 27, 3},
        LongestHeadRunParams{s(1000), 0, 3, 10000020},
        LongestHeadRunParams{s(1000), 27, 3, 10000020},
        AutoCorParams{10, s(1e9 + 30), 0, 3, 1},
        AutoCorParams{10, s(1e9 + 30), 0, 3, 3},
        AutoCorParams{10, s(1e9 + 30), 27, 3, 1},
        AutoCorParams{10, s(1e9 + 30), 27, 3, 3},
        SampleCorrParams{s(2e9), 1},
        SampleCorrParams{s(2e9), 2},
        SampleProdParams{40, s(1e7), 8},
        SampleProdParams{20, s(1e7), 16},
        SampleProdParams{20, s(1e7), 24},
        SampleMeanParams{s(2e7), 30, 0},
        SampleMeanParams{s(2e7), 30, 10},
        RandomWalk1Params{s(1e8), 0, 5, 50},
        RandomWalk1Params{s(1e8), 25, 5, 50},
        RandomWalk1Params{s(1e7), 0, 10, 1000},
        RandomWalk1Params{s(1e7), 20, 10, 1000},
        RandomWalk1Params{s(1e6), 0, 15, 10000},
        RandomWalk1Params{s(1e6), 15, 15, 10000},
        PeriodsInStringsParams{10, s(5e8), 0, 10},
        PeriodsInStringsParams{10, s(5e8), 20, 10},
        SumCollectorParams{s(5e8), 0, 10},
        Fourier3Params{s(1e5), 14, 0, 3},
        Fourier3Params{s(1e5), 14, 27, 3},
        LinearCompParams{s(400020), 0, 1},
        LinearCompParams{s(400020), 29, 1},
        MatrixRankParams{10, s.at_least_1(1e6), 0, 5, 30, 30},
        MatrixRankParams{10, s.at_least_1(1e6), 25, 5, 30, 30},
        MatrixRankParams{1, s.at_least_1(5000), 0, 4, 1000, 1000},
        MatrixRankParams{1, s.at_least_1(5000), 26, 4, 1000, 1000},
        MatrixRankParams{1, s.at_least_1(80), 15, 15, 5000, 5000},
        MatrixRankParams{1, s.at_least_1(80), 0, 30, 5000, 5000},
        AppearanceSpacingsParams{10000000, s.at_least_1(1e9), 0, 3, 15},
        AppearanceSpacingsParams{10000000, s.at_least_1(1e9), 27, 3, 15},
        LempelZivParams{s.count(10), 27, 0, 30},
        LempelZivParams{s.count(10), 27, 15, 15},
    };
}

}  // namespace

std::vector<TestParams> suite_tests(Suite suite, double scale) {
    const Scale s{scale};
    switch (suite) {
        case Suite::kSmallCrush:
            return small_crush(s);
        case Suite::kCrush:
            return crush(s);
        case Suite::kBigCrush:
            return big_crush(s);
    }
    throw std::invalid_argument("testu01_gpu: unknown battery");
}

std::vector<TestParams> select_tests(const std::vector<TestParams>& tests, std::string_view names) {
    const std::string list = std::format(",{},", names);
    std::vector<TestParams> r;
    for (const TestParams& t : tests)
        if (list.find(std::format(",{},", test_name(t))) != std::string::npos) r.push_back(t);
    return r;
}

namespace {

void check(bool ok, std::string_view what) {
    if (!ok) throw std::invalid_argument(std::format("testu01_gpu: {}", what));
}

void validate_one(const PokerParams& p) {
    check(p.d >= 2 && p.d <= 64, "poker: d must be in [2, 64]");
}
void validate_one(const CouponParams& p) {
    check(p.d >= 2 && p.d <= 64, "coupon: d must be in [2, 64]");
}
void validate_one(const ClosePairsBitMatchParams& p) {
    check(p.k >= 1 && p.k <= 64 && p.r >= 0 && p.r <= 31, "cpbitmatch: 1 <= k <= 64, 0 <= r <= 31");
}
void validate_one(const AutoCorParams& p) {
    check(p.s >= 1 && p.s <= 32 && p.r >= 0 && p.r + p.s <= 32 && p.d >= 1 && p.d <= p.s,
          "autocor: 1 <= d <= s <= 32, r + s <= 32");
}
void validate_one(const PeriodsInStringsParams& p) {
    check(p.s >= 2 && p.s <= 32 && p.r >= 0 && p.r + p.s <= 32, "periods: s must be in [2, 32], and r + s <= 32");
}
void validate_one(const LempelZivParams& p) {
    check(p.lg_n >= 3 && p.lg_n <= 28, "lempelziv: n must be in [2^3, 2^28]");
}
template <class T>
void validate_one(const T&) {}

// the parameters of all the tests: the sizes at least 1 (else the functions of TestU01 exit the process), and r the
// bits dropped from an output
template <class T>
void validate_common(const T& p) {
    if constexpr (requires { p.N; }) check(p.N >= 1, std::format("{}: N must be at least 1", T::name));
    if constexpr (requires { p.n; }) check(p.n >= 1, std::format("{}: n must be at least 1", T::name));
    if constexpr (requires { p.K; }) check(p.K >= 1, std::format("{}: K must be at least 1", T::name));
    if constexpr (requires { p.r; }) check(p.r >= 0 && p.r <= 31, std::format("{}: r must be in [0, 31]", T::name));
}

}  // namespace

void validate(const TestParams& t) {
    std::visit(
        [](const auto& p) {
            validate_common(p);
            validate_one(p);
        },
        t);
}

}  // namespace testu01_gpu
