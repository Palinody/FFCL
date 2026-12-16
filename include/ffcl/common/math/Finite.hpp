#pragma once

// The non-finite input contract.
//
// FFCL requires every sample coordinate to be finite. NaN and infinite coordinates are the caller's
// responsibility to filter out before a call: a depth image or a stereo disparity map contains NaN at every
// invalid pixel, and a clustering run over them has no meaningful answer.
//
// With `FFCL_VALIDATE_INPUT` on (the default) the tree build and the fitting entry points check the samples and
// throw `std::invalid_argument` instead of walking non-finite values through the tree, the grid or the MST, and
// the traversers check every query point. With the option off the check compiles to nothing and non-finite input
// is the caller's precondition. A grid the caller built is not checked.
//
// The check reads the exponent bits rather than calling `std::isfinite`. Under `-ffast-math` (which `-Ofast`
// implies) the compiler may assume that no value is NaN or infinite and folds `std::isfinite()` and
// `std::isnan()` to a constant, which would silently turn this validation into a no-op. The bit test is exact
// under any flag set.

#include "ffcl/common/Views.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

// Defined by CMake as 1 or 0. A translation unit that includes the headers without CMake keeps the check on.
#if !defined(FFCL_VALIDATE_INPUT)
#define FFCL_VALIDATE_INPUT 1
#endif

namespace ffcl::common {

// Whether `value` is neither NaN nor infinite. Integral types are always finite.
template <feature_value T>
auto is_finite_value(const T& value) noexcept -> bool {
    static_assert(!std::is_floating_point_v<std::remove_cv_t<T>> || sizeof(T) == sizeof(std::uint32_t) ||
                      sizeof(T) == sizeof(std::uint64_t),
                  "is_finite_value: only 32- and 64-bit floating point types are supported.");

    if constexpr (!std::is_floating_point_v<std::remove_cv_t<T>>) {
        (void)value;
        return true;

    } else if constexpr (sizeof(T) == sizeof(std::uint32_t)) {
        auto bits = std::uint32_t{};
        std::memcpy(&bits, &value, sizeof(bits));
        // a float is non-finite exactly when all of its exponent bits are set
        return (bits & std::uint32_t{0x7F800000}) != std::uint32_t{0x7F800000};

    } else {
        auto bits = std::uint64_t{};
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & std::uint64_t{0x7FF0000000000000}) != std::uint64_t{0x7FF0000000000000};
    }
}

// Throws `std::invalid_argument` on the first non-finite coordinate of a samples view. A no-op for integral
// features, which cannot be non-finite. Compiles to nothing when `FFCL_VALIDATE_INPUT` is 0.
template <samples_view Samples>
void validate_finite_samples(const Samples& samples) {
#if FFCL_VALIDATE_INPUT == 1
    using DataType = feature_type_t<Samples>;

    if constexpr (std::is_floating_point_v<DataType>) {
        const auto* data = samples.data_handle();
        const auto  size = static_cast<std::size_t>(samples.size());

        for (std::size_t position = 0; position < size; ++position) {
            if (!is_finite_value(data[position])) {
                throw std::invalid_argument(
                    "FFCL: a sample coordinate is NaN or infinite. Filter non-finite samples before calling; see "
                    "the 'Non-finite input' section of the README.");
            }
        }
    } else {
        (void)samples;
    }
#else
    (void)samples;
#endif
}

}  // namespace ffcl::common
