// SPDX-License-Identifier: Apache-2.0
//
// The parameters of a generator for testu01_gpu, shared by the host and the device code.
// The file is included by the host code, as well as the device code which is compiled by hiprtc or NVRTC.
#pragma once

#if defined(__HIPCC_RTC__) || defined(__CUDACC_RTC__)
#ifdef __HIPCC_RTC__
// hiprtc has no <cstdint>, and defines the fixed-width types in __hip_internal
using __hip_internal::uint32_t;
using __hip_internal::uint64_t;
#else
// NVRTC has no <cstdint> (without the headers of libcu++)
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#endif
#ifndef UINT32_C
#define UINT32_C(x) x##U
#endif
#ifndef UINT64_C
#define UINT64_C(x) x##ULL
#endif
#else
#include <cstdint>
#endif

namespace testu01_gpu {

//! the outputs generated at once by a thread: testu01_gpu_generate writes those of kLanes consecutive positions
constexpr int kLanes = 16;

//! the words of the parameters of a generator (e.g. its key, or the selection of its streams)
constexpr int kParamWords = 32;

/**
 * @brief The parameters of a generator, passed to every kernel by value.
 */
struct Params {
    uint32_t w[kParamWords];
};

//! the words of the state of a stateful generator
constexpr int kStateWords = 8;

/**
 * @brief The state of a stateful generator in a thread (its words as the source uses them, e.g. a 128-bit LCG state).
 */
struct State {
    uint64_t w[kStateWords];
};

}  // namespace testu01_gpu
