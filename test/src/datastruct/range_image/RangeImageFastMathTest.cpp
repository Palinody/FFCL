// The range-image value checks under -ffast-math. CMake builds this file with `-O3 -ffast-math`.
//
// Under -ffinite-math-only (implied by -ffast-math and -Ofast) the compiler may assume that no floating point
// value is NaN or infinite, and folds `std::isfinite` and `std::isnan` to a constant. `is_positive_finite`,
// `is_finite_number` and `is_nan_number` read the bits instead, so a NaN or an infinity that reaches the
// library in memory (a sensor buffer, a file, an array filled by code built without fast-math) is still
// rejected.
//
// The non-finite values are therefore written here as bit patterns into a buffer and read back out of it: a
// NaN produced as a float value inside a fast-math translation unit is already undefined behaviour there, and
// a NaN returned from a function of floating point type carries the `nnan ninf` assumption with it, which lets
// the optimiser fold the very check under test.

#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"
#include "ffcl/range_segmentation/RangeSegmentation.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

// GCC and clang define __FAST_MATH__ for -ffast-math; MSVC defines _M_FP_FAST for /fp:fast.
#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
#error "RangeImageFastMathTest must be built with -ffast-math (gcc, clang) or /fp:fast (MSVC)"
#endif

using ffcl::RangeSegmentation;
using ffcl::datastruct::is_finite_number;
using ffcl::datastruct::is_nan_number;
using ffcl::datastruct::is_positive_finite;
using ffcl::datastruct::kPi;
using ffcl::datastruct::RangeImageView;
using ffcl::datastruct::SensorGeometry;

constexpr double kDegree = kPi / 180.0;

// A buffer a driver would hand over: finite values, one replaced by `bad_bits`.
template <typename Float, typename Bits>
auto buffer_with(Bits bad_bits) -> std::vector<Float> {
    auto data = std::vector<Float>(4, Float{1});
    std::memcpy(&data[1], &bad_bits, sizeof(bad_bits));
    return data;
}

TEST(RangeImageFastMathTest, NonFiniteRangeValuesAreNoMeasurement) {
    const auto data = std::vector<float>{1.0f, -1.0f, 0.0f, 3.0f};
    auto       view = ffcl::datastruct::make_range_image_view(data.begin(), data.end(), std::size_t{2});

    EXPECT_TRUE(view.is_valid(0));
    EXPECT_FALSE(view.is_valid(1));
    EXPECT_FALSE(view.is_valid(2));
    EXPECT_TRUE(view.is_valid(3));

    for (const std::uint32_t bad_bits : {UINT32_C(0x7FC00000), UINT32_C(0x7F800000), UINT32_C(0xFF800000)}) {
        const auto bad      = buffer_with<float>(bad_bits);
        const auto bad_view = ffcl::datastruct::make_range_image_view(bad.begin(), bad.end(), std::size_t{2});
        EXPECT_FALSE(bad_view.is_valid(1)) << std::hex << bad_bits;
    }
}

TEST(RangeImageFastMathTest, TheBitTestsSeeThroughFastMath) {
    const auto floats = buffer_with<float>(UINT32_C(0x7FC00000));
    EXPECT_FALSE(is_positive_finite(floats[1]));

    const auto doubles = buffer_with<double>(UINT64_C(0x7FF8000000000000));
    EXPECT_FALSE(is_finite_number(doubles[1]));
    EXPECT_TRUE(is_nan_number(doubles[1]));

    const auto infinities = buffer_with<double>(UINT64_C(0x7FF0000000000000));
    EXPECT_FALSE(is_finite_number(infinities[1]));
    EXPECT_FALSE(is_nan_number(infinities[1]));

    const auto finite = std::vector<double>{1.5};
    EXPECT_TRUE(is_finite_number(finite[0]));
    EXPECT_FALSE(is_nan_number(finite[0]));
}

TEST(RangeImageFastMathTest, ANaNScaleIsRejected) {
    const auto data  = std::vector<std::uint16_t>(4, 1);
    const auto scale = buffer_with<double>(UINT64_C(0x7FF8000000000000));

    EXPECT_THROW((RangeImageView<std::uint16_t>{data.begin(), data.end(), std::size_t{2}, scale[1]}),
                 std::invalid_argument);
}

TEST(RangeImageFastMathTest, ANaNOptionIsRejected) {
    const auto geometry = SensorGeometry{4.0 * kDegree, 6.0 * kDegree, 1.0 * kDegree};
    auto       ranges   = std::vector<float>(geometry.n_pixels(), 3.0f);
    const auto image    = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());

    auto       segmentation = RangeSegmentation<float>{geometry};
    const auto nan          = buffer_with<double>(UINT64_C(0x7FF8000000000000));

    EXPECT_THROW(segmentation.set_options(RangeSegmentation<float>::Options{}.angle_threshold(nan[1])),
                 std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(RangeSegmentation<float>::Options{}.range_limits(nan[1], 2.0)),
                 std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(RangeSegmentation<float>::Options{}.range_limits(0.0, nan[1])),
                 std::invalid_argument);
    // the options are unchanged after a rejected set_options
    EXPECT_NO_THROW(segmentation.predict(image));
}

// SensorGeometry checks its angles on the bits, as PinholeGeometry checks its intrinsics.
TEST(RangeImageFastMathTest, NonFiniteSensorAnglesAreRejected) {
    for (const std::uint64_t bad_bits : {UINT64_C(0x7FF8000000000000), UINT64_C(0x7FF0000000000000)}) {
        const auto bad = buffer_with<double>(bad_bits)[1];

        EXPECT_THROW((SensorGeometry{bad, kPi, 1.0 * kDegree}), std::invalid_argument) << std::hex << bad_bits;
        EXPECT_THROW((SensorGeometry{20.0 * kDegree, bad, 1.0 * kDegree}), std::invalid_argument)
            << std::hex << bad_bits;
        EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, bad}), std::invalid_argument) << std::hex << bad_bits;
        EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1.0 * kDegree, bad}), std::invalid_argument)
            << std::hex << bad_bits;
        EXPECT_THROW((SensorGeometry{std::vector<double>{0.0, bad}, kPi, 1.0 * kDegree}), std::invalid_argument)
            << std::hex << bad_bits;
        EXPECT_THROW(SensorGeometry::full_turn(std::vector<double>{bad, 0.0}, 1.0 * kDegree), std::invalid_argument)
            << std::hex << bad_bits;
        EXPECT_THROW(SensorGeometry::full_turn(20.0 * kDegree, bad), std::invalid_argument) << std::hex << bad_bits;
    }
}

}  // namespace
