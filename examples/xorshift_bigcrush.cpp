// SPDX-License-Identifier: Apache-2.0
//
// xorshift_bigcrush [seed] [scale] [tests] [fast] [battery] : run the tests of testu01_gpu on xorshift128 of Marsaglia
// (2003: the state x, y, z, w of 32 bits, an output w per step), as a stateful generator jumping by its characteristic
// polynomial. An F2-linear generator of the transition A (here 128 x 128 over F2) and of the characteristic polynomial
// phi has A^J = g(A) for g(t) = t^J mod phi (Cayley-Hamilton), so a jump of J steps is g(A) x, by the Horner scheme in
// 128 steps of the generator. The program finds phi from the outputs (the Berlekamp-Massey algorithm), and tabulates
// t^(d 2^(w j)) mod phi of the digits d in [1, 2^w) of the positions j of a 64-bit J in base 2^w (kDigitBits = w), put
// into the source of the generator; a seek to the position J applies the polynomials of the nonzero digits of J, at
// most 64 / w of them. Before the tests, the outputs read by the kernels are checked against xorshift128 on the host.
// xorshift128 is F2-linear, so it fails the tests of the linear complexity (MatrixRank of large matrices, LinearComp);
// it fails MaxOft, ClosePairs (t = 5) and Permutation (r = 5) of BigCrush as well, as it does in TestU01 on a CPU.
// For the arguments, see example_main.hpp.
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "example_main.hpp"

namespace {

// the bits of a digit of the jumps: the table has 2^w - 1 polynomials of 16 bytes per digit of the 64 / w digits
constexpr int kDigitBits = 4;
constexpr int kPositions = (64 + kDigitBits - 1) / kDigitBits;
constexpr int kDigits = (1 << kDigitBits) - 1;

// the generator for the device, after the table kJump of the polynomials (the coefficient of t^i at the bit i % 32 of
// the word i / 32; the digit d of the position j at (j kDigits + d - 1) 4): the parameters are the state (w[0..3]: x,
// y, z, w, not all 0); the state of a thread is x | y << 32 (w[0]) and z | w << 32 (w[1])
const char kSource[] = R"(
#define TESTU01_GPU_STATEFUL 1

namespace xorshift {

struct X {
    uint32_t x, y, z, w;
};
__device__ inline void step(X &s) {
    const uint32_t t = s.x ^ (s.x << 11);
    s.x = s.y;
    s.y = s.z;
    s.z = s.w;
    s.w = s.w ^ (s.w >> 19) ^ t ^ (t >> 8);
}
// g(A) x for the polynomial g of the 4 words (the Horner scheme)
__device__ inline X apply(const uint32_t *g, X x) {
    X y = {0, 0, 0, 0};
    for (int k = 3; k >= 0; --k) {
        const uint32_t c = g[k];
#pragma unroll 8
        for (int i = 31; i >= 0; --i) {
            step(y);
            const uint32_t m = 0u - ((c >> i) & 1);
            y.x ^= x.x & m;
            y.y ^= x.y & m;
            y.z ^= x.z & m;
            y.w ^= x.w & m;
        }
    }
    return y;
}

}  // namespace xorshift

__device__ inline void testu01_gpu_seek(const testu01_gpu::Params &p, uint64_t pos, testu01_gpu::State &s) {
    xorshift::X x = {p.w[0], p.w[1], p.w[2], p.w[3]};
    for (int j = 0; pos; ++j, pos >>= kDigitBits) {
        const unsigned d = static_cast<unsigned>(pos & ((1u << kDigitBits) - 1));
        if (d) x = xorshift::apply(kJump + (j * kDigits + d - 1) * 4, x);
    }
    s.w[0] = x.x | static_cast<uint64_t>(x.y) << 32;
    s.w[1] = x.z | static_cast<uint64_t>(x.w) << 32;
}

__device__ inline void testu01_gpu_next(const testu01_gpu::Params &, testu01_gpu::State &s,
                                        uint32_t (&out)[testu01_gpu::kLanes]) {
    xorshift::X x = {static_cast<uint32_t>(s.w[0]), static_cast<uint32_t>(s.w[0] >> 32),
                     static_cast<uint32_t>(s.w[1]), static_cast<uint32_t>(s.w[1] >> 32)};
#pragma unroll
    for (int l = 0; l < testu01_gpu::kLanes; ++l) {
        xorshift::step(x);
        out[l] = x.w;
    }
    s.w[0] = x.x | static_cast<uint64_t>(x.y) << 32;
    s.w[1] = x.z | static_cast<uint64_t>(x.w) << 32;
}
)";

// the generator on the host
struct XorShift128 {
    uint32_t x, y, z, w;
    uint32_t next() {
        const uint32_t t = x ^ (x << 11);
        x = y;
        y = z;
        z = w;
        w = w ^ (w >> 19) ^ t ^ (t >> 8);
        return w;
    }
};

// The polynomials over F2 of degree below 128 (the coefficient of t^i at the bit i), modulo phi = t^128 + low.
using Poly = unsigned __int128;
struct Field {
    Poly low;
    Poly times_t(Poly a) const { return (a << 1) ^ ((a >> 127) ? low : 0); }
    Poly mul(Poly a, Poly b) const {
        Poly r = 0;
        for (int i = 127; i >= 0; --i) {
            r = times_t(r);
            if ((b >> i) & 1) r ^= a;
        }
        return r;
    }
};

// phi of xorshift128: the minimal polynomial of the lowest bits of its outputs (the Berlekamp-Massey algorithm), which
// is phi for a generator of the full period 2^128 - 1 (phi primitive)
Field characteristic_polynomial() {
    XorShift128 g{123456789, 362436069, 521288629, 88675123};
    std::vector<int> s(256);
    for (int &b : s) b = g.next() & 1;
    std::vector<int> c(257, 0), b(257, 0);  // the connection polynomials C(x) = 1 + c1 x + ... + cL x^L
    c[0] = b[0] = 1;
    int L = 0, m = 1;
    for (int n = 0; n < 256; ++n) {
        int d = s[n];
        for (int i = 1; i <= L; ++i) d ^= c[i] & s[n - i];
        if (!d) {
            ++m;
            continue;
        }
        const std::vector<int> t = c;
        for (int i = 0; i + m <= 256; ++i) c[i + m] ^= b[i];
        if (2 * L <= n) {
            L = n + 1 - L;
            b = t;
            m = 1;
        } else {
            ++m;
        }
    }
    if (L != 128) throw std::runtime_error(std::format("xorshift128: the linear complexity is {}, not 128", L));
    Poly low = 0;  // phi(t) = t^L C(1/t) = t^128 + c1 t^127 + ... + c128
    for (int i = 1; i <= 128; ++i)
        if (c[i]) low |= Poly(1) << (128 - i);
    return Field{low};
}

// t^(d 2^(w j)) mod phi of the positions j and the digits d of the jumps
std::vector<Poly> jump_table(const Field &f) {
    std::vector<Poly> table;
    Poly base = 2;  // t^(2^(w j))
    for (int j = 0; j < kPositions; ++j) {
        Poly p = base;
        for (int d = 1; d <= kDigits; ++d) {
            table.push_back(p);
            p = f.mul(p, base);
        }
        base = p;  // t^(2^w 2^(w j))
    }
    return table;
}

// the source of the generator with the table
std::string source(const std::vector<Poly> &table) {
    std::string s = std::format("constexpr int kDigitBits = {}, kDigits = {};\n__device__ const uint32_t kJump[{}] = {{",
                                kDigitBits, kDigits, table.size() * 4);
    for (size_t i = 0; i < table.size(); ++i)
        for (int k = 0; k < 4; ++k)
            s += std::format("{}{:#x}", i || k ? "," : "", static_cast<uint32_t>(table[i] >> (32 * k)));
    return s + "};\n" + kSource;
}

// the state after J steps: g(A) x of g = t^J mod phi
XorShift128 jump(const Field &f, XorShift128 x, uint64_t J) {
    Poly g = 1, p = 2;  // t^J, t^(2^i)
    for (; J; J >>= 1, p = f.mul(p, p))
        if (J & 1) g = f.mul(g, p);
    XorShift128 y{0, 0, 0, 0};
    for (int i = 127; i >= 0; --i) {
        y.next();
        if ((g >> i) & 1) y = {y.x ^ x.x, y.y ^ x.y, y.z ^ x.z, y.w ^ x.w};
    }
    return y;
}

uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

testu01_gpu::Params params_of(uint64_t seed) {
    uint64_t x = seed;
    testu01_gpu::Params p{};
    do {
        const uint64_t a = splitmix64(x), b = splitmix64(x);
        p.w[0] = static_cast<uint32_t>(a), p.w[1] = static_cast<uint32_t>(a >> 32);
        p.w[2] = static_cast<uint32_t>(b), p.w[3] = static_cast<uint32_t>(b >> 32);
    } while (!(p.w[0] | p.w[1] | p.w[2] | p.w[3]));
    return p;
}

// The outputs of the kernels against those of the host, from the start (stepped on the host) and from far, every digit
// of the jumps nonzero (jumped on the host by t^J mod phi, of the binary method): every thread of the kernel seeks to
// its share.
void check(const Field &f, const testu01_gpu::Generator &gen, const testu01_gpu::Params &p) {
    for (const uint64_t first : {UINT64_C(0), UINT64_C(0xfedcba9876543210), UINT64_C(0x0123456789abcdef)}) {
        const size_t count = (size_t(1) << 22) + 12347;
        const std::vector<uint32_t> x = testu01_gpu::outputs(gen, p, first, count);
        XorShift128 h = jump(f, {p.w[0], p.w[1], p.w[2], p.w[3]}, first);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t want = h.next();
            if (x[i] != want)
                throw std::runtime_error(
                    std::format("xorshift128: the output at {} is {:#x}, not {:#x}", first + i, x[i], want));
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    Field f;
    std::string src;
    try {
        f = characteristic_polynomial();
        src = source(jump_table(f));
    } catch (const std::exception &e) {
        std::cerr << std::format("error: {}\n", e.what());
        return 1;
    }
    return example::main(argc, argv, src.c_str(), "xorshift", params_of,
                         [&](const testu01_gpu::Generator &gen, const testu01_gpu::Params &p) { check(f, gen, p); });
}
