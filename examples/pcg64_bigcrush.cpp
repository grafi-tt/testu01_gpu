// SPDX-License-Identifier: Apache-2.0
//
// pcg64_bigcrush [seed] [scale] [tests] [fast] [battery] : run the tests of testu01_gpu on PCG64 (PCG XSL RR 128/64,
// that of NumPy), as a stateful generator: every 64-bit output gives two 32-bit outputs, its low half first. A thread
// jumps to its first position by advancing the 128-bit LCG in O(log n) steps (the binary method of Brown, "Random
// Number Generation with Arbitrary Strides", 1994), then steps it. The state and the increment are those of
// pcg64_srandom with the seed expanded by SplitMix64. Before the tests, the outputs read by the kernels are checked
// against the generator on the host. For the arguments, see example_main.hpp.
#include <cstdint>
#include <format>
#include <stdexcept>

#include "example_main.hpp"

namespace {

// the generator for the device: the state is the state of the LCG (w[0], w[1]: low, high), its increment (w[2], w[3],
// odd), and the upper half of an output not read yet (w[4]) if w[5]
const char kSource[] = R"(
namespace pcg64 {

struct U128 {
    uint64_t lo, hi;
};
__device__ inline U128 mul(U128 a, U128 b) {
    return {a.lo * b.lo, __umul64hi(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo};
}
__device__ inline U128 add(U128 a, U128 b) {
    const uint64_t lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo)};
}
__device__ inline U128 mult() { return {UINT64_C(0x4385df649fccf645), UINT64_C(0x2360ed051fc65da4)}; }

__device__ inline U128 step(U128 s, U128 inc) { return add(mul(s, mult()), inc); }
__device__ inline uint64_t output(U128 s) {
    const uint64_t x = s.hi ^ s.lo;
    const unsigned rot = static_cast<unsigned>(s.hi >> 58);
    return x >> rot | x << ((64 - rot) & 63);
}
// the state after delta steps (Brown 1994)
__device__ inline U128 advance(U128 s, uint64_t delta, U128 inc) {
    U128 am = {1, 0}, ap = {0, 0}, m = mult(), c = inc;
    for (; delta; delta >>= 1) {
        if (delta & 1) {
            am = mul(am, m);
            ap = add(mul(ap, m), c);
        }
        c = mul(add(m, U128{1, 0}), c);
        m = mul(m, m);
    }
    return add(mul(am, s), ap);
}

}  // namespace pcg64

static_assert(testu01_gpu::kLanes % 2 == 0, "two outputs per step");

// (from the position 0: no half of an output left)
__device__ inline void testu01_gpu_jump(testu01_gpu::State &s, uint64_t n) {
    const pcg64::U128 inc = {s.w[2], s.w[3]};
    pcg64::U128 x = pcg64::advance({s.w[0], s.w[1]}, n >> 1, inc);
    s.w[5] = n & 1;
    if (n & 1) {  // the upper half of the output of the next step first
        x = pcg64::step(x, inc);
        s.w[4] = pcg64::output(x) >> 32;
    }
    s.w[0] = x.lo;
    s.w[1] = x.hi;
}

__device__ inline void testu01_gpu_next(testu01_gpu::State &s, uint32_t (&out)[testu01_gpu::kLanes]) {
    const pcg64::U128 inc = {s.w[2], s.w[3]};
    pcg64::U128 x = {s.w[0], s.w[1]};
    if (s.w[5]) {  // (the same for all the calls of a thread)
        out[0] = static_cast<uint32_t>(s.w[4]);
#pragma unroll
        for (int l = 1; l + 1 < testu01_gpu::kLanes; l += 2) {
            x = pcg64::step(x, inc);
            const uint64_t y = pcg64::output(x);
            out[l] = static_cast<uint32_t>(y);
            out[l + 1] = static_cast<uint32_t>(y >> 32);
        }
        x = pcg64::step(x, inc);
        const uint64_t y = pcg64::output(x);
        out[testu01_gpu::kLanes - 1] = static_cast<uint32_t>(y);
        s.w[4] = y >> 32;
    } else {
#pragma unroll
        for (int l = 0; l < testu01_gpu::kLanes; l += 2) {
            x = pcg64::step(x, inc);
            const uint64_t y = pcg64::output(x);
            out[l] = static_cast<uint32_t>(y);
            out[l + 1] = static_cast<uint32_t>(y >> 32);
        }
    }
    s.w[0] = x.lo;
    s.w[1] = x.hi;
}
)";

// the generator on the host
struct Pcg64 {
    using u128 = unsigned __int128;
    static constexpr u128 kMult = static_cast<u128>(0x2360ed051fc65da4) << 64 | 0x4385df649fccf645;
    u128 state, inc;
    void step() { state = state * kMult + inc; }
    uint64_t next64() {
        step();
        const uint64_t x = static_cast<uint64_t>(state >> 64) ^ static_cast<uint64_t>(state);
        const unsigned rot = static_cast<unsigned>(state >> 122);
        return x >> rot | x << ((64 - rot) & 63);
    }
    // pcg64_srandom
    Pcg64(u128 initstate, u128 initseq) : state(0), inc(initseq << 1 | 1) {
        step();
        state += initstate;
        step();
    }
    Pcg64(u128 state, u128 inc, int) : state(state), inc(inc) {}
    // delta steps at once (Brown 1994)
    void advance(uint64_t delta) {
        u128 am = 1, ap = 0, m = kMult, c = inc;
        for (; delta; delta >>= 1) {
            if (delta & 1) {
                am *= m;
                ap = ap * m + c;
            }
            c *= m + 1;
            m *= m;
        }
        state = am * state + ap;
    }
};

uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

testu01_gpu::State state_of(uint64_t seed) {
    uint64_t x = seed;
    Pcg64::u128 w[4];
    for (auto &v : w) v = splitmix64(x);
    const Pcg64 g(w[0] << 64 | w[1], w[2] << 64 | w[3]);
    testu01_gpu::State s{};
    s.w[0] = static_cast<uint64_t>(g.state), s.w[1] = static_cast<uint64_t>(g.state >> 64);
    s.w[2] = static_cast<uint64_t>(g.inc), s.w[3] = static_cast<uint64_t>(g.inc >> 64);
    return s;
}

// The outputs of the kernels against those of the host, from the start and from far: every thread of the kernel jumps
// to its share (of 16 or 17 outputs, so to both halves of the 64-bit outputs).
void check(const testu01_gpu::Generator &gen, const testu01_gpu::State &s) {
    for (const uint64_t first : {uint64_t(0), (uint64_t(1) << 44) + 12345}) {
        const size_t count = (size_t(1) << 22) + 12347;
        const std::vector<uint32_t> x = testu01_gpu::outputs(gen, s, first, count);
        Pcg64 h(static_cast<Pcg64::u128>(s.w[1]) << 64 | s.w[0], static_cast<Pcg64::u128>(s.w[3]) << 64 | s.w[2], 0);
        h.advance(first / 2);
        uint64_t pos = first, y = pos % 2 ? h.next64() : 0;
        for (size_t i = 0; i < count; ++i, ++pos) {
            if (pos % 2 == 0) y = h.next64();
            const uint32_t want = static_cast<uint32_t>(pos % 2 ? y >> 32 : y);
            if (x[i] != want)
                throw std::runtime_error(std::format("pcg64: the output at {} is {:#x}, not {:#x}", pos, x[i], want));
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    return example::main(argc, argv, kSource, "pcg64", state_of, check);
}
