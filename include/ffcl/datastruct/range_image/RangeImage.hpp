#pragma once

// A range image: one range measurement per pixel of a sensor, as a non-owning rank-2 view.
//
// A range image is not a dataset. In a dataset the rows are interchangeable samples and the columns are
// features; in a range image both axes are spatial, a pixel's neighbours are the pixels next to it and its
// value is a distance along the pixel's ray. The two are separate types on purpose, so a depth image cannot
// be clustered as `n_rows` samples of `n_columns` features by mistake.
//
// The view keeps the caller's buffer as it is:
//
//  - floating point values are metres, or any unit with `scale`; NaN, infinities and values <= 0 mean
//    "no measurement";
//  - quantized unsigned integers (a 16-bit depth image in millimetres, for instance) mean "no measurement"
//    at 0, and `scale` converts one unit into metres. Signed integers and `bool` are rejected: neither has
//    a usable "no measurement" value.
//
// A per-pixel class mask travels separately (`RangeMaskView`), so filtering pixels by class never modifies
// or copies the range buffer. The buffer is row-major, contiguous and never copied; the view only keeps the
// address of its first value, so only contiguous iterators are accepted: a deque's iterators are random
// access, but its blocks are not one array, and indexing past the first block would read other memory.

#include "ffcl/common/Constraints.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ffcl::datastruct {

// ---------------------------------------------------------------------------------------------------------------
// Value types
// ---------------------------------------------------------------------------------------------------------------

// Floating point ranges: NaN, infinities and values <= 0 are "no measurement".
template <typename T>
inline constexpr bool is_floating_range_value_v =
    std::is_same_v<std::remove_cv_t<T>, float> || std::is_same_v<std::remove_cv_t<T>, double>;

// Quantized ranges: unsigned integers, 0 is "no measurement", one unit is `scale` metres.
template <typename T>
inline constexpr bool is_quantized_range_value_v =
    std::is_integral_v<std::remove_cv_t<T>> && std::is_unsigned_v<std::remove_cv_t<T>> &&
    !std::is_same_v<std::remove_cv_t<T>, bool>;

template <typename T>
inline constexpr bool is_range_value_v = is_floating_range_value_v<T> || is_quantized_range_value_v<T>;

// A per-pixel class id: an unsigned integer, 0 meaning "no class".
template <typename T>
inline constexpr bool is_mask_value_v =
    std::is_integral_v<std::remove_cv_t<T>> && std::is_unsigned_v<std::remove_cv_t<T>> &&
    !std::is_same_v<std::remove_cv_t<T>, bool>;

// Whether a double is a finite number, tested on its bits. Under -ffast-math (which -Ofast implies) the compiler
// assumes that NaN and infinity never occur: std::isfinite folds to true, and a comparison such as `!(x > 0)`
// may be rewritten into one that a NaN passes. Every check of a caller-provided parameter goes through here.
//
// The parameter is a reference, not a value. Under -ffast-math clang marks a `double` parameter `ninf nnan`, and
// then folds the bit test below to `true` for every argument: the check would silently stop working. A
// reference carries no such assumption.
inline auto is_finite_number(const double& value) -> bool {
    auto bits = std::uint64_t{};
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & std::uint64_t{0x7ff0000000000000}) != std::uint64_t{0x7ff0000000000000};
}

// Whether a double is NaN, tested on its bits (see `is_finite_number`).
inline auto is_nan_number(const double& value) -> bool {
    auto bits = std::uint64_t{};
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & std::uint64_t{0x7fffffffffffffff}) > std::uint64_t{0x7ff0000000000000};
}

// Whether a floating range value is a measurement: positive (sign bit clear), not zero, and finite (exponent not
// all ones), tested on its bits for the reason given above.
template <typename Float, typename std::enable_if_t<is_floating_range_value_v<Float>, int> = 0>
auto is_positive_finite(const Float& value) -> bool {
    using Bits = std::conditional_t<sizeof(Float) == sizeof(std::uint32_t), std::uint32_t, std::uint64_t>;

    static_assert(sizeof(Bits) == sizeof(Float), "is_positive_finite: unsupported floating point width.");

    auto bits = Bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    // the bits of +infinity: everything below them, except 0, is a positive finite number
    constexpr auto kSign     = static_cast<Bits>(Bits{1} << (8 * sizeof(Bits) - 1));
    constexpr auto kMantissa = static_cast<Bits>((Bits{1} << (std::numeric_limits<Float>::digits - 1)) - 1);
    constexpr auto kInfinity = static_cast<Bits>((kSign - 1) & ~kMantissa);
    return bits != 0 && bits < kInfinity;
}

namespace detail {

// `std::to_address`, which is C++20, for a dereferenceable iterator. A pointer is returned as it is; a standard
// iterator exposes its element through `operator->`. A checked iterator (libstdc++'s debug mode) asserts in
// `operator->` that it is dereferenceable, so this is never called on the first iterator of an empty range.
template <typename T>
constexpr auto to_address(T* pointer) noexcept -> T* {
    return pointer;
}

template <typename IteratorType>
constexpr auto to_address(const IteratorType& iterator) -> decltype(iterator.operator->()) {
    return iterator.operator->();
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------
// The range image view
// ---------------------------------------------------------------------------------------------------------------

template <typename Value, typename Index = std::size_t>
class RangeImageView {
  public:
    static_assert(is_range_value_v<Value>,
                  "RangeImageView: the value type must be float, double or an unsigned integer other than bool.");
    static_assert(std::is_integral_v<Index> && std::is_unsigned_v<Index> && !std::is_same_v<Index, bool>,
                  "RangeImageView: the index type must be an unsigned integer other than bool.");

    using ValueType     = std::remove_cv_t<Value>;
    using IndexType     = Index;
    using Iterator      = const ValueType*;
    using ConstIterator = const ValueType*;

    // Floating point values are metres by default; quantized values have no meaningful default unit, so
    // their constructors require the scale.
    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, ValueType> &&
                                            is_floating_range_value_v<ValueType>,
                                        int> = 0>
    RangeImageView(IteratorType first, Index n_rows, Index n_columns)
      : RangeImageView(first, n_rows, n_columns, 1.0) {}

    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, ValueType>, int> = 0>
    RangeImageView(IteratorType first, Index n_rows, Index n_columns, const double& scale)
      : data_{n_rows == 0 || n_columns == 0 ? nullptr : detail::to_address(first)}
      , n_rows_{n_rows}
      , n_columns_{n_columns}
      , scale_{checked_scale(scale)} {
        check_extents();
    }

    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, ValueType> &&
                                            is_floating_range_value_v<ValueType>,
                                        int> = 0>
    RangeImageView(IteratorType first, IteratorType last, Index n_columns)
      : RangeImageView(first, last, n_columns, 1.0) {}

    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, ValueType>, int> = 0>
    RangeImageView(IteratorType first, IteratorType last, Index n_columns, const double& scale)
      : data_{first == last ? nullptr : detail::to_address(first)}
      , n_rows_{n_rows_of(first, last, n_columns)}
      , n_columns_{n_columns}
      , scale_{checked_scale(scale)} {
        check_extents();
    }

    auto data() const -> const ValueType* {
        return data_;
    }

    auto n_rows() const -> Index {
        return n_rows_;
    }

    auto n_columns() const -> Index {
        return n_columns_;
    }

    auto n_pixels() const -> Index {
        return static_cast<Index>(n_rows_ * n_columns_);
    }

    auto scale() const -> double {
        return scale_;
    }

    auto begin() const -> ConstIterator {
        return data_;
    }

    auto end() const -> ConstIterator {
        return data_ + n_pixels();
    }

    // The raw value of a pixel (row major), in the buffer's own unit.
    auto raw(Index pixel) const -> ValueType {
        return data_[pixel];
    }

    auto value(Index row, Index column) const -> ValueType {
        return data_[row * n_columns_ + column];
    }

    // Whether a pixel holds a measurement.
    auto is_valid(Index pixel) const -> bool {
        return is_valid_value(raw(pixel));
    }

    // The measurement of a pixel in metres (meaningless for an invalid pixel).
    auto metres(Index pixel) const -> double {
        return static_cast<double>(raw(pixel)) * scale_;
    }

    static auto is_valid_value(ValueType value) -> bool {
        if constexpr (is_floating_range_value_v<ValueType>) {
            return is_positive_finite(value);
        } else {
            return value != ValueType{0};
        }
    }

  private:
    template <typename IteratorType>
    static auto n_rows_of(const IteratorType& first, const IteratorType& last, Index n_columns) -> Index {
        if (n_columns == 0) {
            throw std::invalid_argument("RangeImageView: the column count must be positive.");
        }
        const auto n_values = static_cast<std::size_t>(last - first);
        if (n_values == 0 || n_values % static_cast<std::size_t>(n_columns) != 0) {
            throw std::invalid_argument(
                "RangeImageView: the buffer must hold a whole number of rows of `n_columns` values.");
        }
        // the row count is checked before it is narrowed to the index type, which would wrap it
        const auto n_rows = n_values / static_cast<std::size_t>(n_columns);
        if (n_rows > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
            throw std::invalid_argument("RangeImageView: the pixel count does not fit in the index type.");
        }
        return static_cast<Index>(n_rows);
    }

    static auto checked_scale(const double& scale) -> double {
        // The finiteness is tested on the bits: under -ffast-math the compiler assumes that NaN never occurs, so
        // the comparisons alone let a NaN scale through.
        if (!is_finite_number(scale) || !(scale > 0.0)) {
            throw std::invalid_argument("RangeImageView: the scale must be a finite positive number of metres.");
        }
        return scale;
    }

    void check_extents() const {
        if (n_rows_ == 0 || n_columns_ == 0) {
            throw std::invalid_argument("RangeImageView: the image must have at least one row and one column.");
        }
        if (n_rows_ > std::numeric_limits<Index>::max() / n_columns_) {
            throw std::invalid_argument("RangeImageView: the pixel count does not fit in the index type.");
        }
    }

    const ValueType* data_;
    Index            n_rows_;
    Index            n_columns_;
    double           scale_;
};

template <typename T>
struct is_range_image_view : std::false_type {};

template <typename Value, typename Index>
struct is_range_image_view<RangeImageView<Value, Index>> : std::true_type {};

template <typename T>
inline constexpr bool is_range_image_view_v = is_range_image_view<std::remove_cv_t<std::remove_reference_t<T>>>::value;

// ---------------------------------------------------------------------------------------------------------------
// The mask view
// ---------------------------------------------------------------------------------------------------------------

// A per-pixel class id over plain memory, with the same extents as the range image it filters. It is a range
// image of unsigned class ids whose 0 means "no class", so the extents, the buffer and the validity rules are
// the ones of `RangeImageView`.
template <typename Mask, typename Index = std::size_t>
class RangeMaskView {
  public:
    static_assert(is_mask_value_v<Mask>, "RangeMaskView: the class id must be an unsigned integer other than bool.");

    using MaskType      = std::remove_cv_t<Mask>;
    using IndexType     = Index;
    using Iterator      = const MaskType*;
    using ConstIterator = const MaskType*;

    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, MaskType>, int> = 0>
    RangeMaskView(IteratorType first, Index n_rows, Index n_columns)
      : classes_{first, n_rows, n_columns, 1.0} {}

    template <typename IteratorType,
              typename std::enable_if_t<is_contiguous_iterator_v<IteratorType, MaskType>, int> = 0>
    RangeMaskView(IteratorType first, IteratorType last, Index n_columns)
      : classes_{first, last, n_columns, 1.0} {}

    auto data() const -> const MaskType* {
        return classes_.data();
    }

    auto n_rows() const -> Index {
        return classes_.n_rows();
    }

    auto n_columns() const -> Index {
        return classes_.n_columns();
    }

    auto n_pixels() const -> Index {
        return classes_.n_pixels();
    }

    auto begin() const -> ConstIterator {
        return classes_.begin();
    }

    auto end() const -> ConstIterator {
        return classes_.end();
    }

    auto class_of(Index pixel) const -> MaskType {
        return classes_.raw(pixel);
    }

    // Class 0 is "no class": the pixel is filtered out.
    auto is_masked(Index pixel) const -> bool {
        return classes_.is_valid(pixel);
    }

  private:
    RangeImageView<MaskType, Index> classes_;
};

template <typename T>
struct is_range_mask_view : std::false_type {};

template <typename Mask, typename Index>
struct is_range_mask_view<RangeMaskView<Mask, Index>> : std::true_type {};

template <typename T>
inline constexpr bool is_range_mask_view_v = is_range_mask_view<std::remove_cv_t<std::remove_reference_t<T>>>::value;

// ---------------------------------------------------------------------------------------------------------------
// Construction helpers
// ---------------------------------------------------------------------------------------------------------------

// Floating point values are metres unless a scale is given.
//
// `n_columns` does not take part in the deduction of `Index`: a plain `2048` would otherwise make the index type
// `int`, which the view rejects. The index type is `std::size_t` unless it is given explicitly.
template <typename Index = std::size_t,
          typename IteratorType,
          typename std::enable_if_t<is_floating_range_value_v<typename std::iterator_traits<IteratorType>::value_type>,
                                    int> = 0>
auto make_range_image_view(IteratorType first, IteratorType last, type_identity_t<Index> n_columns)
    -> RangeImageView<typename std::iterator_traits<IteratorType>::value_type, Index> {
    return RangeImageView<typename std::iterator_traits<IteratorType>::value_type, Index>{first, last, n_columns};
}

// Quantized values need their scale, so it has no default here.
template <typename Index = std::size_t, typename IteratorType>
auto make_range_image_view(IteratorType first, IteratorType last, type_identity_t<Index> n_columns, const double& scale)
    -> RangeImageView<typename std::iterator_traits<IteratorType>::value_type, Index> {
    return RangeImageView<typename std::iterator_traits<IteratorType>::value_type, Index>{first,
                                                                                          last,
                                                                                          n_columns,
                                                                                          scale};
}

template <typename Index = std::size_t, typename IteratorType>
auto make_range_mask_view(IteratorType first, IteratorType last, type_identity_t<Index> n_columns)
    -> RangeMaskView<typename std::iterator_traits<IteratorType>::value_type, Index> {
    return RangeMaskView<typename std::iterator_traits<IteratorType>::value_type, Index>{first, last, n_columns};
}

}  // namespace ffcl::datastruct
