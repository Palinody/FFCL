#pragma once

// The non-finite input contract.
//
// FFCL requires every sample coordinate to be finite. NaN and infinite coordinates have no meaningful
// clustering answer: a depth image or a stereo disparity map contains NaN at every invalid pixel, and the
// caller has to filter those out before a call.
//
// `FFCL_VALIDATE_INPUT` (a CMake option, ON by default, and ON when the macro is left undefined)
// decides whether the library enforces that contract. With it on, the entry points check the samples and
// the query points and throw `std::invalid_argument`; with it off, the checks compile to nothing and
// non-finite input is a caller precondition whose result is unspecified (a NaN can make a distance
// comparison false, so a search may return an arbitrary neighbour). The switch exists because the sample
// check is O(n * d) per fit and the query check O(d) per query; the benchmark measures both settings.
//
// The Boruvka iteration bound does not depend on the switch: it is a safety net that stops a non-finite
// edge weight from leaving the component count unchanged and spinning forever.
//
// The check reads the exponent bits rather than calling `std::isfinite`. Under `-ffast-math` (which
// `-Ofast` implies) the compiler may assume that no value is NaN or infinite and folds
// `std::isfinite()` and `std::isnan()` to a constant, which would silently turn this validation into a
// no-op. The bit test is exact under any flag set.

#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

// Defined by CMake as 1 or 0. A translation unit that includes the headers without this project's CMake
// target keeps the documented default instead of silently losing every check.
#if !defined(FFCL_VALIDATE_INPUT)
#define FFCL_VALIDATE_INPUT 1
#endif

namespace ffcl::common {

// Whether `value` is neither NaN nor infinite. Integral types are always finite.
template <typename T>
bool is_finite_value(const T& value) noexcept {
    static_assert(
        !std::is_floating_point_v<T> || sizeof(T) == sizeof(std::uint32_t) || sizeof(T) == sizeof(std::uint64_t),
        "is_finite_value: only 32- and 64-bit floating point types are supported.");

    if constexpr (!std::is_floating_point_v<T>) {
        (void)value;
        return true;

    } else if constexpr (sizeof(T) == sizeof(std::uint32_t)) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        // a float is non-finite exactly when all of its exponent bits are set
        return (bits & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);

    } else {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT64_C(0x7FF0000000000000)) != UINT64_C(0x7FF0000000000000);
    }
}

// Throws `std::invalid_argument` on the first non-finite coordinate of a flat, row-major sample array.
// A no-op for integral features, which cannot be non-finite.
template <typename SamplesIterator>
void validate_finite_samples(const SamplesIterator& samples_range_first, const SamplesIterator& samples_range_last) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    if constexpr (std::is_floating_point_v<DataType>) {
        for (auto sample_it = samples_range_first; sample_it != samples_range_last; ++sample_it) {
            if (!is_finite_value(*sample_it)) {
                throw std::invalid_argument(
                    "FFCL: a sample coordinate is NaN or infinite. Filter non-finite samples before calling; "
                    "see the 'Non-finite input' section of the README.");
            }
        }
    } else {
        (void)samples_range_first;
        (void)samples_range_last;
    }
}

}  // namespace ffcl::common
