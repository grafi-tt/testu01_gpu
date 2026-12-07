// SPDX-License-Identifier: Apache-2.0
//
// The statistics of the tests on the host, after TestU01: the chi-squares, the Anderson-Darling tests and the
// probabilities of the categories of the tests, the statistics of ClosePairs, and the tests computed on the host
// (the Berlekamp-Massey algorithm of LinearComp and the LZ78 parsing of LempelZiv).
#pragma once

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace testu01_gpu {

// the smallest expected count of a category of a chi-square (the smaller ones are merged)
inline constexpr double kMinExpected = 10;

// The Berlekamp-Massey algorithm on the bits s[0..n) (scomp_LinearComp of TestU01), on the host with the
// polynomials and the reversed sequence packed in 64-bit words: the linear complexity L, the number of the
// jumps of the complexity, and the numbers of the jumps of each size (cnt[1..jmax], those above jmax at jmax).
// The loops over the words have no branches inside, so that the compiler vectorizes them (with the SIMD of
// the host architecture, e.g. TESTU01_GPU_HOST_FLAGS=-march=native of the build).
void berlekamp_massey(const std::vector<uint8_t>& s, int jmax, long& L, long& numj, std::vector<long>& cnt);

// LempelZiv: the number of the words of the LZ78 parsing of the n bits of the values x (the s bits
// (x << r) >> (32 - s) of every value, the most significant first), as scomp_LempelZiv of TestU01 (a word
// left incomplete at the end counts if its node has children); the trie in arrays of the children
long lz78(const std::vector<uint32_t>& x, long long n, int r, int s);

// the Anderson-Darling statistic of the values (sorted here) and its p-value
std::pair<double, double> anderson_darling(std::vector<double> v);

// The statistics of ClosePairs over N replications, as in TestU01: NP, the AD test of the N values
// 1 - exp(-W_1) of the closest pairs; mNP, the AD test of the N p-values of the AD tests of the m
// values 1 - exp(-(W_i - W_{i-1})) of every replication (the spacings of the jumps, i.i.d. U(0, 1));
// mNP1, the AD test of these N m values; mNP2, the AD test of the jumps W <= m of all the replications
// divided by m (uniform given their number); NJumps, the number of these jumps against a Poisson
// distribution of the mean N m; mNP2S, the AD test of them after the spacings transform of TestU01.
struct CpStats {
    std::string_view name;
    double stat, p;
};
std::vector<CpStats> close_pairs_stats(const std::vector<std::vector<uint32_t>>& reps, long long n, int t, int m);

// The chi-square statistic of the counts against the probabilities for n observations, after merging
// the categories whose expected counts are below kMinExpected into their neighbours (from both ends).
struct Chi2 {
    double x;
    long df;
};
Chi2 chi2(const std::vector<unsigned long long>& obs, const std::vector<double>& prob, long long n);

// the chi-square of the observed numbers obs against the expected numbers e of the classes, by the merging and the
// floating-point operations of TestU01 (gofs_MergeClasses: from the low end, a class of fewer than 10 expected
// joined with the next ones until 10, and a last class still below 10 joined with the previous one; then gofs_Chi2)
Chi2 chi2_gofs(const std::vector<unsigned long long>& obs, std::vector<double> e);

// the sum of the values of the N replications as TestU01 takes it, for the same floating-point result: sorted
// (gofw_ActiveTests2 sorts them in place), summed in that order and divided by N (statcoll_Average), times N
double sum_stat(std::vector<double> v);

// The correlations of the strings of s bits (s <= 32) and their populations (the numbers of strings of each), in the
// order of TestU01 (CreateCorr of sstring.c, after Guibas and Odlyzko): the correlations of length i are built from
// those of every length j <= i - 2 (as 10...0C for a correlation C of length j), and the correlation 11...1 last.
std::vector<std::pair<uint32_t, long long>> correlations(int s);

// the probabilities of the number of distinct values among k values in [0, d) (index 0..k)
std::vector<double> poker_prob(int d, int k);

// the probabilities of the number of values until all of [0, d) appear (index 0..tmax, tmax lumped)
std::vector<double> coupon_prob(int d, int tmax);

// the probabilities of the gap lengths for an interval of probability w (index 0..tmax, tmax lumped)
std::vector<double> gap_prob(double w, int tmax);

// the smallest tmax whose lumped tail of the probabilities from f(t) has an expected count below
// kMinExpected for n observations (searched up to limit)
template <class F>
int lump_point(F tail_after, long long n, int lo, int limit) {
    int t = lo;
    while (t < limit && tail_after(t) * n >= kMinExpected) ++t;
    return t;
}

}  // namespace testu01_gpu
