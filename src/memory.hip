// SPDX-License-Identifier: Apache-2.0
//
// The computations on the device memory of the tests (see memory.hpp), with rocThrust or Thrust.
#include "memory.hpp"

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <cfloat>

namespace testu01_gpu {

namespace {

// a bijection of the 64-bit keys (SplitMix64's finalizer, as mix64 of the device code)
struct Mix64 {
    __host__ __device__ uint64_t operator()(uint64_t z) const {
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }
};

void sort_keys(unsigned long long* a, long long n) {
    const thrust::device_ptr<unsigned long long> p(a);
    thrust::sort(p, p + n);
}

// The bits of the parts of n keys when they don't fit in cap (2^pb parts, of about n / 2^pb keys, with
// room for their fluctuations).
int part_bits(long long n, long long cap) {
    int pb = 1;
    for (;; ++pb) {
        const double e = std::ldexp(static_cast<double>(n), -pb);
        if (e * 1.05 + 8 * std::sqrt(e) + 1000 <= static_cast<double>(cap)) return pb;
    }
}

// The terms of the Anderson-Darling statistic of TestU01 (gofs_AndersonDarling) of the sorted keys k[i] of
// the ranks off + i + 1 among N, as u = (k + 1/2) / 2^64 (for the fast mode, which sums them on GPU).
struct AdTerm {
    const unsigned long long* k;
    long long off, N;
    __host__ __device__ double operator()(long long i) const {
        const double eps = DBL_EPSILON / 2;  // gofs_EpsilonAD
        double u = (static_cast<double>(k[i]) + 0.5) * 0x1p-64, u1 = u;
        if (u <= eps)
            u1 = u = eps;
        else if (u >= 1 - eps)
            u1 = 1 - eps;
        const long long j = off + i + 1;
        return (2.0 * j - 1) * log(u) + (1.0 + 2.0 * (N - j)) * log1p(-u1);
    }
};

// AppearanceSpacings: the term log(i - prev) of the key k[i] (block << ibits | index) of the sorted keys, prev
// being the index of the key before it if it has the same block (the most recent occurrence of the block),
// else 0 (TestU01 counts from 0 for a block not seen yet); 0 for the Q blocks of the initialization
struct AppearTerm {
    const unsigned long long* k;
    int ibits;
    long long Q;
    __host__ __device__ double operator()(long long i) const {
        const unsigned long long mask = (1ULL << ibits) - 1, idx = k[i] & mask;
        if (static_cast<long long>(idx) < Q) return 0;
        const unsigned long long prev = i > 0 && (k[i - 1] >> ibits) == (k[i] >> ibits) ? k[i - 1] & mask : 0;
        return log(static_cast<double>(idx - prev));
    }
};

// The number of the keys a[0..n) equal to another one before them (the collisions): by the hash table, in
// passes over the keys (faster than sorting them).
long long count_equal_keys(const Kernels& kn, Mem& m, const unsigned long long* a, long long n) {
    if (n < 2) return 0;
    const int pb = m.hash.prepare(n);
    for (uint64_t part = 0; part < UINT64_C(1) << pb; ++part)
        launch(kn.insert, kBlocks, kThreads, 0, a, n, m.hash.table(pb, part));
    return m.hash.collisions();
}

// The collisions of the part `part` of 2^pb of the keys of f (by the top pb bits of their hashes) for count_equal; a
// part too large, of many equal keys, is split further.
long long count_equal_part(const Kernels& kn, Mem& m, const Launch& f, int pb, uint64_t part) {
    CK(gpuMemset(m.keys.count, 0, sizeof(unsigned long long)));
    f(Sink{m.keys.a, m.keys.count, m.keys.cap, pb, 64, 1, part});
    const long long c = m.keys.read_count();
    if (c <= m.keys.cap) return count_equal_keys(kn, m, m.keys.a, c);
    if (pb >= 40) throw TestFailure("too many equal keys for the memory budget");
    return count_equal_part(kn, m, f, pb + 1, 2 * part) + count_equal_part(kn, m, f, pb + 1, 2 * part + 1);
}

// the part `part` of 2^pb of the keys of f (by their top pb bits) for sorted_parts, sorted; a part too large, of
// many equal keys, is split further
void sorted_part(const Kernels& kn, Mem& m, int kbits, const Launch& f, const PartFn& part_fn, int pb, uint64_t part) {
    CK(gpuMemset(m.keys.count, 0, sizeof(unsigned long long)));
    f(Sink{m.keys.a, m.keys.count, m.keys.cap, pb, kbits, 0, part});
    const long long c = m.keys.read_count();
    if (c <= m.keys.cap) {
        sort_keys(m.keys.a, c);
        part_fn(m.keys.a, c);
        return;
    }
    if (pb >= kbits) throw TestFailure("too many equal points for the memory budget");
    sorted_part(kn, m, kbits, f, part_fn, pb + 1, 2 * part);
    sorted_part(kn, m, kbits, f, part_fn, pb + 1, 2 * part + 1);
}

// The grid for the pairs of n points of t coordinates closer than dlim (in units of 2^-32): the number
// g of gridded coordinates and the cells c per coordinate (at most 2^32 / dlim, so that a cell is at
// least as wide as dlim, and c^g <= kMaxCells) of the least work, about the neighbouring cells visited
// (3^g / 2 per point) plus the pairs compared (n (3 / c)^g / 2 per point); g = 0 compares all pairs.
CpGrid cp_grid(long long n, int t, uint32_t dlim) {
    CpGrid best{t, 0, 1, dlim, 1};
    double best_cost = 0.5 * static_cast<double>(n);
    const double cmax = std::floor(std::ldexp(1.0, 32) / dlim);
    for (int g = 1; g <= std::min(t, detail::kCpMaxGrid); ++g) {
        double c = std::min(cmax, std::floor(std::pow(static_cast<double>(CpBuffers::kMaxCells), 1.0 / g) + 1e-9));
        while (std::pow(c, g) > CpBuffers::kMaxCells) --c;
        if (c < 3) break;
        const double cost = 0.5 * std::pow(3.0, g) + 0.5 * static_cast<double>(n) * std::pow(3 / c, g);
        if (cost < best_cost) {
            best_cost = cost;
            best = {t, g, static_cast<uint32_t>(c), dlim, static_cast<uint32_t>(std::pow(c, g))};
        }
    }
    return best;
}

// The distances below gr.dlim of the pairs of the np points in buf.pts but those of two points outside the
// core [core_lo, core_lo + core_w) of the first coordinate, added to buf.dist (counted by buf.ndist).
void cp_find(const Kernels& kn, CpBuffers& buf, const CpGrid& gr, long long np, int t, uint32_t core_lo,
             uint64_t core_w) {
    CK(gpuMemset(buf.count, 0, sizeof(unsigned) * gr.cells));
    launch(kn.cp_cells, kBlocks, kThreads, 0, static_cast<const uint32_t*>(buf.pts), np, gr, buf.cell, buf.count);
    // the start of every cell (the exclusive prefix sum of the counts), and the cursors of the scatter
    const thrust::device_ptr<unsigned> cnt(buf.count);
    const thrust::device_ptr<unsigned long long> st(buf.start), cur(buf.cursor);
    thrust::exclusive_scan(cnt, cnt + gr.cells, st, 0ULL);
    thrust::copy(st, st + gr.cells, cur);
    launch(kn.cp_scatter, kBlocks, kThreads, 0, static_cast<const uint32_t*>(buf.pts), np, t,
           static_cast<const uint32_t*>(buf.cell), buf.cursor, buf.sorted);
    launch(kn.cp_pairs, kBlocks, kThreads, 0, static_cast<const uint32_t*>(buf.sorted), np, gr,
           static_cast<const unsigned long long*>(buf.start), static_cast<const unsigned*>(buf.count), core_lo, core_w,
           buf.dist, buf.ndist, CpBuffers::kCap);
}

// The close pairs of the slab [lo, lo + w) of the first coordinate: its points and those of the margin
// [lo - dlim, lo) below it (made again from the positions), and the pairs of a point of the slab; a slab of
// too many points (a very uneven generator) is split.
void cp_slab(const Kernels& kn, CpBuffers& buf, const CpGrid& gr, const Params& g, uint64_t base, long long n, int t,
             uint64_t lo, uint64_t w) {
    const uint64_t span = w + gr.dlim;
    if (span > (UINT64_C(1) << 32) || w <= gr.dlim) throw TestFailure("ClosePairs: the memory budget is too small");
    const long long pcap = buf.ncoords / t;
    CK(gpuMemset(buf.nslab, 0, sizeof(unsigned long long)));
    launch(kn.cp_slab, kBlocks, kThreads, 0, g, base, n, t, static_cast<uint32_t>(lo - gr.dlim), span, buf.pts,
           buf.nslab, pcap);
    unsigned long long c;
    CK(gpuMemcpy(&c, buf.nslab, sizeof c, gpuMemcpyDeviceToHost));
    if (static_cast<long long>(c) > pcap) {
        cp_slab(kn, buf, gr, g, base, n, t, lo, w / 2);
        cp_slab(kn, buf, gr, g, base, n, t, lo + w / 2, w - w / 2);
        return;
    }
    cp_find(kn, buf, gr, static_cast<long long>(c), t, static_cast<uint32_t>(lo), w);
}

}  // namespace

// The number of the keys equal to an earlier one among the n keys of f (the collisions), by the hash table:
// the keys stored once if they fit in the memory (for keys costly to make, as those of CollisionPermut),
// else by the parts of their hashes (equal keys have equal hashes), the keys being made again for every
// part. Either way the count is the same.
long long count_equal(const Kernels& kn, Mem& m, long long n, const Launch& f) {
    const long long cap = m.key_cap();
    if (n <= cap) {
        m.keys.ensure(n);
        f(Sink{m.keys.a, m.keys.count, n, 0, 64, 0, 0});
        return count_equal_keys(kn, m, m.keys.a, n);
    }
    m.keys.ensure(cap);
    const int pb = part_bits(n, cap);
    long long c = 0;
    for (uint64_t part = 0; part < UINT64_C(1) << pb; ++part) c += count_equal_part(kn, m, f, pb, part);
    return c;
}

// The n keys of kbits bits of f, sorted, in increasing parts part_fn(keys, count) (the keys in m.keys.a):
// all at once if they fit in the memory, else by the parts of their top bits, the keys being made again
// for every part.
void sorted_parts(const Kernels& kn, Mem& m, long long n, int kbits, const Launch& f, const PartFn& part_fn) {
    const long long cap = m.key_cap();
    if (n <= cap) {
        m.keys.ensure(n);
        f(Sink{m.keys.a, m.keys.count, n, 0, kbits, 0, 0});
        sort_keys(m.keys.a, n);
        part_fn(m.keys.a, n);
        return;
    }
    m.keys.ensure(cap);
    const int pb = std::min(part_bits(n, cap), kbits);
    for (uint64_t part = 0; part < UINT64_C(1) << pb; ++part) sorted_part(kn, m, kbits, f, part_fn, pb, part);
}

// CollisionOver (and sknuth_Collision, with non-overlapping points): the number of collisions of n overlapping
// (or non-overlapping) points in 2^(b * t) cells (the points are made again for every pass of the hash table, which is
// cheaper than storing them; no memory grows with n)
long long collision_over(const Kernels& kn, Mem& m, const Tuples& tup, const Params& g, Counters& ctr, long long n) {
    const uint64_t stride = tup.overlap ? Counters::stride(n, 1, 0, tup.t - 1) : Counters::stride(n, tup.t, 0),
                   base = ctr.take(stride);
    const int pb = m.hash.prepare(n);
    for (uint64_t part = 0; part < UINT64_C(1) << pb; ++part) {
        Sink sk{};
        sk.h = m.hash.table(pb, part);
        launch(kn.points, kBlocks, kThreads, 0, tup, g, base, stride, n, sk);
    }
    return m.hash.collisions();
}

// BirthdaySpacings: the number of collisions among the spacings of n sorted points of b * t bits. If the
// points don't fit in the memory, they are sorted by the parts of their top bits (made again for every
// part), and their spacings (hashed) go to buckets on the host by the top bits of their hashes, whose
// collisions are counted one bucket at a time.
long long birthday_spacings(const Kernels& kn, Mem& m, const Tuples& tup, const Params& g, Counters& ctr, long long n) {
    const uint64_t stride = Counters::stride(n, tup.t, 0), base = ctr.take(stride);
    const Launch pts = [&](const Sink& sk) { launch(kn.points, kBlocks, kThreads, 0, tup, g, base, stride, n, sk); };
    const long long cap = m.key_cap();
    if (n <= cap) {  // the points sorted in a, their spacings inserted into the hash table
        m.keys.ensure(n);
        pts(Sink{m.keys.a, m.keys.count, n, 0, 64, 0, 0});
        sort_keys(m.keys.a, n);
        const int pb = m.hash.prepare(n - 1);
        for (uint64_t part = 0; part < UINT64_C(1) << pb; ++part)
            launch(kn.spacings, kBlocks, kThreads, 0, static_cast<const unsigned long long*>(m.keys.a), n,
                   m.hash.table(pb, part), static_cast<unsigned long long*>(nullptr));
        return m.hash.collisions();
    }
    const int hb = part_bits(n, cap);
    std::vector<std::vector<unsigned long long>> bucket(size_t(1) << hb);
    thrust::device_vector<unsigned long long> bounds(bucket.size());
    for (size_t j = 0; j < bucket.size(); ++j) bounds[j] = static_cast<unsigned long long>(j) << (64 - hb);
    thrust::device_vector<long long> at(bucket.size());
    std::vector<long long> hat(bucket.size() + 1);
    bool have_last = false;
    unsigned long long last = 0;
    sorted_parts(kn, m, n, tup.b * tup.t, pts, [&](unsigned long long* a, long long c) {
        if (c == 0) return;
        unsigned long long first;
        CK(gpuMemcpy(&first, a, sizeof first, gpuMemcpyDeviceToHost));
        if (have_last) {  // the spacing across the parts
            const unsigned long long h = Mix64()(first - last);
            bucket[h >> (64 - hb)].push_back(h);
        }
        CK(gpuMemcpy(&last, a + c - 1, sizeof last, gpuMemcpyDeviceToHost));
        have_last = true;
        if (c < 2) return;
        launch(kn.spacings, kBlocks, kThreads, 0, static_cast<const unsigned long long*>(a), c, HashTable{}, m.keys.b);
        const thrust::device_ptr<unsigned long long> sp(m.keys.b);
        thrust::transform(sp, sp + c - 1, sp, Mix64());
        thrust::sort(sp, sp + c - 1);
        thrust::lower_bound(sp, sp + c - 1, bounds.begin(), bounds.end(), at.begin());
        thrust::copy(at.begin(), at.end(), hat.begin());
        hat.back() = c - 1;
        for (size_t j = 0; j < bucket.size(); ++j) {
            const size_t o = bucket[j].size(), k = static_cast<size_t>(hat[j + 1] - hat[j]);
            bucket[j].resize(o + k);
            if (k)
                CK(gpuMemcpy(bucket[j].data() + o, m.keys.b + hat[j], sizeof(unsigned long long) * k,
                             gpuMemcpyDeviceToHost));
        }
    });
    long long eq = 0;
    for (auto& bk : bucket) {
        const long long k = static_cast<long long>(bk.size());
        if (k <= m.keys.cap) {
            if (k) CK(gpuMemcpy(m.keys.a, bk.data(), sizeof(unsigned long long) * k, gpuMemcpyHostToDevice));
            eq += count_equal_keys(kn, m, m.keys.a, k);
        } else {  // a bucket too large (of many equal spacings): on the host
            std::sort(bk.begin(), bk.end());
            for (long long i = 1; i < k; ++i) eq += bk[i] == bk[i - 1];
        }
        std::vector<unsigned long long>().swap(bk);
    }
    return eq;
}

// ClosePairs: the sorted distances (in units of 2^-32) of the close pairs of n points of t coordinates
// (consecutive outputs from the next counters) in the torus, with the maximum norm. TestU01 collects
// the pairs whose jump W = n (n - 1) / 2 * 2^t * d^t (the volume of the ball of the distance d, times
// the pairs; an exponential of mean 1 for the closest pair) is at most max(m, the m-th smallest W).
// They are those among the pairs closer than the distance of W = B, from B = 2m (about 2m pairs),
// enlarged if fewer than m are found (or reduced if more than kCap are, for a very bad generator). If the
// points don't fit in the memory, they are taken by slabs of their first coordinate (see cp_slab); the
// pairs found are the same.
std::vector<uint32_t> close_pairs(const Kernels& kn, Mem& m, const Params& g, Counters& ctr, long long n, int t,
                                  int mm) {
    const long long nc = n * t;
    const uint64_t base = ctr.take(Counters::stride(nc, 1, 0));
    const long long want = CpBuffers::coords_for(m.budget, nc);
    if (!m.cp || m.cp->ncoords < want) {
        m.cp.reset();
        m.cp = std::make_unique<CpBuffers>(want);
    }
    CpBuffers& buf = *m.cp;
    const bool slabs = nc > buf.ncoords;
    if (slabs && t > kLanes) throw TestFailure("ClosePairs: too many coordinates for the slabs");
    if (!slabs) launch(kn.cp_outputs, kBlocks, kThreads, 0, g, base, nc, buf.pts);
    const double pairs_vol = 0.5 * static_cast<double>(n) * (n - 1.0) * std::ldexp(1.0, t);  // W = pairs_vol * d^t
    const uint32_t all = (UINT32_C(1) << 31) + 1;                                            // above any distance
    double B = 2.0 * mm;
    for (int iter = 0;; ++iter) {
        const double d = std::pow(B / pairs_vol, 1.0 / t);
        const uint32_t dlim =
            d >= 0.5 ? all : std::max(UINT32_C(1), static_cast<uint32_t>(std::ceil(std::ldexp(d, 32))));
        const CpGrid gr = cp_grid(n, t, dlim);
        CK(gpuMemset(buf.ndist, 0, sizeof(unsigned)));
        if (!slabs) {
            cp_find(kn, buf, gr, n, t, 0, UINT64_C(1) << 32);
        } else {  // 2^sb slabs of about n (2^-sb + dlim 2^-32) points each
            const long long pcap = buf.ncoords / t;
            int sb = 1;
            for (; sb < 24; ++sb) {
                const double e =
                    static_cast<double>(n) * (std::ldexp(1.0, -sb) + std::ldexp(static_cast<double>(dlim), -32));
                if (e * 1.05 + 8 * std::sqrt(e) + 1000 <= static_cast<double>(pcap)) break;
            }
            for (uint64_t sl = 0; sl < UINT64_C(1) << sb; ++sl)
                cp_slab(kn, buf, gr, g, base, n, t, sl << (32 - sb), UINT64_C(1) << (32 - sb));
        }
        unsigned nd;
        CK(gpuMemcpy(&nd, buf.ndist, sizeof nd, gpuMemcpyDeviceToHost));
        if (iter < 40 && nd < static_cast<unsigned>(mm) && dlim < all) {
            B *= 4;
            continue;
        }
        if (iter < 40 && nd > CpBuffers::kCap && dlim > 1) {
            B /= 2;
            continue;
        }
        std::vector<uint32_t> dist(std::min(nd, CpBuffers::kCap));
        CK(gpuMemcpy(dist.data(), buf.dist, sizeof(uint32_t) * dist.size(), gpuMemcpyDeviceToHost));
        std::sort(dist.begin(), dist.end());
        return dist;
    }
}

// The sum of the terms of the Anderson-Darling statistic of TestU01 of the c sorted keys k (u = (k + 1/2) / 2^64) of
// the ranks off + 1, ..., off + c among n, on GPU (for the fast mode).
double ad_terms_sum(const unsigned long long* k, long long c, long long off, long long n) {
    return thrust::transform_reduce(thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(c),
                                    AdTerm{k, off, n}, 0.0, thrust::plus<double>());
}

// The sum of the terms log(i - prev) of AppearanceSpacings of the c sorted keys k (block << ibits | index), on GPU.
double appear_terms_sum(const unsigned long long* k, long long c, int ibits, long long Q) {
    return thrust::transform_reduce(thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(c),
                                    AppearTerm{k, ibits, Q}, 0.0, thrust::plus<double>());
}

}  // namespace testu01_gpu
