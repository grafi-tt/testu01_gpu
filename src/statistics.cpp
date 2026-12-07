// SPDX-License-Identifier: Apache-2.0
//
// The statistics of the tests on the host (see statistics.hpp), with probdist of TestU01.
#include "statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

extern "C" {
#include <fbar.h>
#include <fdist.h>
#include <fmass.h>
#include <gofs.h>
#include <gofw.h>
}

#include "testu01_gpu.hpp"

namespace testu01_gpu {

void berlekamp_massey(const std::vector<uint8_t>& s, int jmax, long& L, long& numj, std::vector<long>& cnt) {
    const long n = static_cast<long>(s.size()), W = n / 64 + 4;
    std::vector<uint64_t> R(W + 1, 0), C(W, 0), B(W, 0), T(W, 0);
    for (long p = 0; p < n; ++p)  // R[p] = s[n - 1 - p], so that s[k - i] = R[n - 1 - k + i]
        if (s[n - 1 - p]) R[p / 64] |= UINT64_C(1) << (p % 64);
    cnt.assign(jmax + 1, 0);
    C[0] = B[0] = 1;
    L = numj = 0;
    long m = -1, lenb = 0;  // B has the degree at most lenb
    for (long k = 0; k < n; ++k) {
        // the discrepancy: the parity of sum_{i=0..L} c_i s[k - i] (c_0 = 1)
        const long off = n - 1 - k, q = off / 64, nw = L / 64 + 1;
        const int sh = static_cast<int>(off % 64);
        uint64_t acc = 0;
        const uint64_t *Rq = R.data() + q, *Cp = C.data();
        if (sh) {
            for (long w = 0; w < nw - 1; ++w) acc ^= Cp[w] & ((Rq[w] >> sh) | (Rq[w + 1] << (64 - sh)));
        } else {
            for (long w = 0; w < nw - 1; ++w) acc ^= Cp[w] & Rq[w];
        }
        {  // the last word, of the coefficients up to L
            uint64_t rw = Rq[nw - 1] >> sh;
            if (sh) rw |= Rq[nw] << (64 - sh);
            uint64_t cw = Cp[nw - 1];
            if (L % 64 != 63) cw &= (UINT64_C(1) << (L % 64 + 1)) - 1;
            acc ^= cw & rw;
        }
        if (!(__builtin_popcountll(acc) & 1)) continue;
        const bool grow = 2 * L <= k;
        if (grow) std::copy(C.begin(), C.begin() + nw, T.begin());
        const long sft = k - m, ws = sft / 64, nb = lenb / 64 + 1;
        const int bs = static_cast<int>(sft % 64);
        uint64_t* Cw = C.data() + ws;
        const uint64_t* Bp = B.data();
        if (bs) {  // C ^= B x^(k - m): B << bs word by word, with the carry of the word before
            Cw[0] ^= Bp[0] << bs;
            for (long w = 1; w < nb; ++w) Cw[w] ^= (Bp[w] << bs) | (Bp[w - 1] >> (64 - bs));
            Cw[nb] ^= Bp[nb - 1] >> (64 - bs);
        } else {
            for (long w = 0; w < nb; ++w) Cw[w] ^= Bp[w];
        }
        if (grow) {
            const long Ln = k + 1 - L;
            ++numj;
            ++cnt[std::min<long>(std::labs(k + 1 - 2 * Ln), jmax)];
            std::fill(B.begin(), B.begin() + nb, 0);
            std::copy(T.begin(), T.begin() + nw, B.begin());
            lenb = L;
            L = Ln;
            m = k;
        }
    }
}

long lz78(const std::vector<uint32_t>& x, long long n, int r, int s) {
    std::vector<int32_t> ch(2, 0);  // the children (0 for none: the root is no child) of every node
    ch.reserve(static_cast<size_t>(2.4 * static_cast<double>(n) / std::log2(static_cast<double>(n))) + 64);
    long W = 0;
    long long i = 0;
    size_t vi = 0;
    int k = s - 1;
    uint32_t Y = (x[0] << r) >> (32 - s);
    while (i < n) {
        int32_t node = 0;
        for (;;) {
            const int bit = (Y >> k) & 1;
            const int32_t next = ch[2 * node + bit];
            if (next) {
                node = next;
                ++i;
            } else {  // a new word
                ++W;
                const int32_t nn = static_cast<int32_t>(ch.size() / 2);
                ch[2 * node + bit] = nn;
                ch.push_back(0);
                ch.push_back(0);
                node = nn;
                ++i;
                if (i < n && --k < 0) {
                    Y = (x[++vi] << r) >> (32 - s);
                    k = s - 1;
                }
                break;
            }
            if (i >= n) {
                if (ch[2 * node] || ch[2 * node + 1]) ++W;
                break;
            }
            if (--k < 0) {
                Y = (x[++vi] << r) >> (32 - s);
                k = s - 1;
            }
        }
    }
    return W;
}

std::pair<double, double> anderson_darling(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    v.insert(v.begin(), 0.0);  // the arrays of TestU01 start at 1
    const long n = static_cast<long>(v.size()) - 1;
    const double a2 = gofs_AndersonDarling(v.data(), n);
    return {a2, fbar_AndersonDarling(n, a2)};
}

std::vector<CpStats> close_pairs_stats(const std::vector<std::vector<uint32_t>>& reps, long long n, int t, int m) {
    const double pairs_vol = 0.5 * static_cast<double>(n) * (n - 1.0) * std::ldexp(1.0, t);
    std::vector<double> wn, pad, wni, y;
    for (const auto& dist : reps) {
        std::vector<double> w(m, HUGE_VAL);  // missing pairs (fewer than m found) count as far
        for (size_t i = 0; i < dist.size(); ++i) {
            const double wi = pairs_vol * std::pow(std::ldexp(static_cast<double>(dist[i]), -32), t);
            if (static_cast<int>(i) < m) w[i] = wi;
            if (wi <= m) y.push_back(wi / m);
        }
        wn.push_back(-std::expm1(-w[0]));
        std::vector<double> u(m);
        double prev = 0;
        for (int i = 0; i < m; ++i) {
            u[i] = w[i] == HUGE_VAL ? 1.0 : -std::expm1(-(w[i] - prev));
            prev = w[i];
        }
        wni.insert(wni.end(), u.begin(), u.end());
        pad.push_back(anderson_darling(u).second);
    }
    std::vector<CpStats> s;
    const auto np = anderson_darling(wn), mnp = anderson_darling(pad), mnp1 = anderson_darling(wni);
    s.push_back({"NP", np.first, np.second});
    s.push_back({"mNP", mnp.first, mnp.second});
    s.push_back({"mNP1", mnp1.first, mnp1.second});
    const long N = static_cast<long>(reps.size());
    if (!y.empty()) {
        const auto mnp2 = anderson_darling(y);
        s.push_back({"mNP2", mnp2.first, mnp2.second});
    }
    fmass_INFO mass = fmass_CreatePoisson(static_cast<double>(N) * m);
    const long jumps = static_cast<long>(y.size());
    s.push_back(
        {"NJumps", static_cast<double>(jumps), gofw_pDisc(fdist_Poisson2(mass, jumps), fbar_Poisson2(mass, jumps))});
    fmass_DeletePoisson(mass);
    if (!y.empty()) {
        std::vector<double> v = y, sp(y.size() + 1);
        std::sort(v.begin(), v.end());
        v.insert(v.begin(), 0.0);
        gofs_DiffD(v.data(), sp.data(), 1, jumps, 0.0, 1.0);
        gofs_IterateSpacings(v.data(), sp.data(), jumps);
        const auto mnp2s = anderson_darling(std::vector<double>(v.begin() + 1, v.end()));
        s.push_back({"mNP2S", mnp2s.first, mnp2s.second});
    }
    return s;
}

Chi2 chi2(const std::vector<unsigned long long>& obs, const std::vector<double>& prob, long long n) {
    std::vector<double> o, e;
    double ao = 0, ae = 0;
    for (size_t i = 0; i < prob.size(); ++i) {  // merge from the low end, pushing small classes up
        ao += obs[i];
        ae += prob[i] * n;
        if (ae >= kMinExpected) {
            o.push_back(ao);
            e.push_back(ae);
            ao = ae = 0;
        }
    }
    if (ae > 0 || ao > 0) {  // the rest of the high end joins the last class
        if (e.empty()) throw TestFailure("too few observations");
        o.back() += ao;
        e.back() += ae;
    }
    double x = 0;
    for (size_t i = 0; i < o.size(); ++i) x += (o[i] - e[i]) * (o[i] - e[i]) / e[i];
    return {x, static_cast<long>(o.size()) - 1};
}

Chi2 chi2_gofs(const std::vector<unsigned long long>& obs, std::vector<double> e) {
    const long smax0 = static_cast<long>(e.size()) - 1;
    std::vector<long> loc(e.size());
    long ncl = 0, s = 0, s0 = 0, smin = 0, smax = smax0;
    while (s <= smax) {
        if (e[s] < kMinExpected) {
            s0 = s;
            double somme = e[s];
            while (somme < kMinExpected && s < smax) {
                e[s] = 0.0;
                ++s;
                somme += e[s];
            }
            e[s] = somme;
            for (long j = s0; j <= s; ++j) loc[j] = s;
        } else {
            loc[s] = s;
        }
        ++ncl;
        ++s;
    }
    smin = loc[smin];
    if (e[smax] < kMinExpected) {
        if (s0 > smin) --s0;
        e[s0] += e[smax];
        e[smax] = 0.0;
        --ncl;
        for (long j = s0 + 1; j <= smax; ++j) loc[j] = s0;
        smax = s0;
    }
    if (ncl < 2) throw TestFailure("fewer than two classes");
    std::vector<double> cnt(e.size(), 0.0);
    for (long j = 0; j <= smax0; ++j) cnt[loc[j]] += static_cast<double>(obs[j]);
    double x = 0;
    for (long j = smin; j <= smax; ++j)
        if (e[j] > 0.0) {
            const double d = cnt[j] - e[j];
            x += d * d / e[j];
        }
    return {x, ncl - 1};
}

double sum_stat(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (const double x : v) sum += x;
    const double N = static_cast<double>(v.size());
    return N * (sum / N);
}

std::vector<std::pair<uint32_t, long long>> correlations(int s) {
    struct Corr {
        int nb;
        uint64_t c;
        long long pop;
        int ext = -1, ext0 = -1;  // the smallest extension, and the next one (indices in all)
    };
    std::vector<Corr> all{{0, 0, 1}, {1, 1, 2}};
    std::vector<std::vector<int>> lists(s + 1);
    lists[0] = {0};
    lists[1] = {1};
    const auto psi = [](uint64_t c, long j, long k) -> long long {
        if (k > j) return 0;
        if (k <= 0) return 1LL << -k;
        return static_cast<long long>(c >> (j - k) & 1);
    };
    for (int i = 2; i <= s; ++i) {
        for (int j = 0; j <= i - 2; ++j)
            for (size_t q = 0; q < lists[j].size(); ++q) {
                const int cj = lists[j][q];
                long long p = all[cj].pop * psi(all[cj].c, j, 2L * j - i);
                if (q + 1 == lists[j].size())
                    p -= 2 * psi(all[cj].c, j, 2L * j + 2 - i);  // 1C: only for C = 11...1, the last
                for (int e = all[cj].ext; e >= 0 && all[e].nb <= (i + j) / 2; e = all[e].ext0)
                    p -= all[e].pop * psi(all[cj].c, j, 2L * all[e].nb - i);
                if (p <= 0) continue;
                uint64_t c = 1;
                for (int k = 0; k < j; ++k)
                    if (all[cj].c >> k & 1) c |= UINT64_C(1) << (k + i - j);
                all.push_back({i, c, p});
                const int ni = static_cast<int>(all.size()) - 1;
                if (all[cj].ext < 0) {
                    all[cj].ext = ni;
                } else {
                    int e = all[cj].ext;
                    while (all[e].ext0 >= 0) e = all[e].ext0;
                    all[e].ext0 = ni;
                }
                lists[i].push_back(ni);
            }
        all.push_back({i, i == 64 ? ~UINT64_C(0) : (UINT64_C(1) << i) - 1, 2});
        lists[i].push_back(static_cast<int>(all.size()) - 1);
    }
    std::vector<std::pair<uint32_t, long long>> out;
    for (const int i : lists[s]) out.push_back({static_cast<uint32_t>(all[i].c), all[i].pop});
    return out;
}

std::vector<double> poker_prob(int d, int k) {
    std::vector<double> p(k + 1, 0.0);
    p[0] = 1;
    for (int i = 0; i < k; ++i)
        for (int m = std::min(i + 1, d); m >= 0; --m) p[m] = p[m] * m / d + (m > 0 ? p[m - 1] * (d - m + 1) / d : 0.0);
    return p;
}

std::vector<double> coupon_prob(int d, int tmax) {
    std::vector<double> q(d + 1, 0.0), p(tmax + 1, 0.0);  // q[c]: c distinct values so far, not finished
    q[0] = 1;
    double sum = 0;
    for (int s = 1; s < tmax; ++s) {
        for (int c = d - 1; c >= 0; --c) {
            const double stay = q[c] * c / d, move = q[c] * (d - c) / d;
            q[c] = stay;
            if (c + 1 == d)
                p[s] = move;
            else
                q[c + 1] += move;
        }
        sum += p[s];
    }
    p[tmax] = std::max(0.0, 1 - sum);
    return p;
}

std::vector<double> gap_prob(double w, int tmax) {
    std::vector<double> p(tmax + 1);
    double tail = 1;
    for (int j = 0; j < tmax; ++j) {
        p[j] = w * tail;
        tail *= 1 - w;
    }
    p[tmax] = tail;
    return p;
}

}  // namespace testu01_gpu
