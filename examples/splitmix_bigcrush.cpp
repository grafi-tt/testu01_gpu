// SPDX-License-Identifier: Apache-2.0
//
// splitmix_bigcrush [seed] [scale] [tests] [fast] [battery] : run the tests of testu01_gpu on the upper 32 bits of
// SplitMix64, as a counter-based generator: the output at the position i is that of the state
// seed + (i + 1) * 0x9e3779b97f4a7c15, and a jump adds to the position. An example of the library, and a check of the
// tests on a good generator (the p-values are uniform). For the arguments, see example_main.hpp.
// The generator source is the same for HIP and CUDA (TESTU01_GPU_CUDA).
#include <cstdint>

#include "example_main.hpp"

namespace {

// the generator for the device: the state is the seed (w[0]) and the position (w[1]), from which the outputs are computed
const char kSource[] = R"(
__device__ inline void testu01_gpu_jump(testu01_gpu::State &s, uint64_t n) { s.w[1] += n; }

__device__ inline void testu01_gpu_next(testu01_gpu::State &s, uint32_t (&out)[testu01_gpu::kLanes]) {
    const uint64_t seed = s.w[0], pos = s.w[1];
#pragma unroll
    for (int l = 0; l < testu01_gpu::kLanes; ++l) {
        uint64_t z = seed + (pos + l + 1) * UINT64_C(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        out[l] = static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }
    s.w[1] = pos + testu01_gpu::kLanes;
}
)";

}  // namespace

int main(int argc, char **argv) {
    return example::main(argc, argv, kSource, "splitmix", [](uint64_t seed) {
        testu01_gpu::State state{};
        state.w[0] = seed;  // (and the position 0)
        return state;
    });
}
