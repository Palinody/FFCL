// The non-finite check under -ffast-math. CMake builds this file with `-O3 -ffast-math`.
//
// Under -ffinite-math-only (implied by -ffast-math and -Ofast) the compiler may assume that no floating
// point value is NaN or infinite, and folds `std::isfinite` to true. `is_finite_value` reads the exponent
// bits instead, so a NaN or an infinity that reaches the library in memory (a sensor buffer, a file, an
// array filled by code built without fast-math) is still rejected. The non-finite values are therefore
// written here as bit patterns into the sample buffer, never produced as float values: a NaN created as a
// value inside a fast-math translation unit is already undefined behaviour there, before any library call.

#include <gtest/gtest.h>

#include "ffcl/common/math/Finite.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// The buffer a driver would hand over: finite samples, one coordinate replaced by `bad_bits`.
template <typename Float, typename Bits>
auto buffer_with(Bits bad_bits) -> std::vector<Float> {
    auto data = std::vector<Float>(8, Float{1});
    std::memcpy(&data[5], &bad_bits, sizeof(bad_bits));
    return data;
}

// The test is only meaningful under fast-math, which has to be on for it to prove anything. GCC and
// clang define __FAST_MATH__ for -ffast-math; MSVC defines _M_FP_FAST for /fp:fast.
#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
#error "FiniteFastMathTest must be built with -ffast-math (gcc, clang) or /fp:fast (MSVC)"
#endif

TEST(FiniteFastMathTest, FloatNaNAndInfinityInMemoryAreRejected) {
    for (const std::uint32_t bad_bits : {UINT32_C(0x7FC00000), UINT32_C(0x7F800000), UINT32_C(0xFF800000)}) {
        const auto data = buffer_with<float>(bad_bits);

        EXPECT_FALSE(ffcl::common::is_finite_value(data[5])) << std::hex << bad_bits;
        EXPECT_THROW(ffcl::common::validate_finite_samples(data.begin(), data.end()), std::invalid_argument)
            << std::hex << bad_bits;
    }
}

TEST(FiniteFastMathTest, DoubleNaNAndInfinityInMemoryAreRejected) {
    for (const std::uint64_t bad_bits :
         {UINT64_C(0x7FF8000000000000), UINT64_C(0x7FF0000000000000), UINT64_C(0xFFF0000000000000)}) {
        const auto data = buffer_with<double>(bad_bits);

        EXPECT_FALSE(ffcl::common::is_finite_value(data[5])) << std::hex << bad_bits;
        EXPECT_THROW(ffcl::common::validate_finite_samples(data.begin(), data.end()), std::invalid_argument)
            << std::hex << bad_bits;
    }
}

TEST(FiniteFastMathTest, FiniteBuffersAreAccepted) {
    const auto data = std::vector<float>(8, 1.0F);

    EXPECT_NO_THROW(ffcl::common::validate_finite_samples(data.begin(), data.end()));
}

}  // namespace
