// SPDX-License-Identifier: Apache-2.0
//
// The state of a generator for testu01_gpu, shared by the host and the device code.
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

//! the outputs generated at once by a thread: testu01_gpu_next writes those of kLanes consecutive positions
constexpr int kLanes = 16;

/**
 * @brief The number of 64-bit words in the state of a generator.
 *
 * It's fixed to accommodate 1024-bit state at now, enough for typical PRNGs (except mersenne twisters). Note that
 * some unused words don't cause noticable slowdown, since GPU registers aren't allocated for such words.
 */
constexpr int kStateWords = 16;

/**
 * @brief The state of a generator.
 *
 * The state at the position 0 is given to the tests, and passed to every kernel by value; every thread copies it and
 * jumps to its first position.
 */
struct State {
    uint64_t w[kStateWords];
};

}  // namespace testu01_gpu
