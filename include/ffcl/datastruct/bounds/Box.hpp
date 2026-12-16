#pragma once

// Axis-aligned boxes: one `Segment` per feature.
//
// A box that is built and modified (the KD-tree build) owns its segments in a `Box<T, NFeatures>`, which is a
// `std::array` for a compile-time feature count and a `std::vector` otherwise. A box that is only read (a
// tree node's box, a window into the tree's flat segment array) is a `BoxView<T, NFeatures>`, a `std::span`.
// The distances below take any contiguous range of segments, so they work on both, and a static extent
// fixes their loop count at compile time.

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/bounds/Segment.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>

namespace ffcl::datastruct::bounds {

template <feature_value T, std::size_t NFeatures = dynamic_extent>
using Box = features_array_t<Segment<T>, NFeatures>;

template <feature_value T, std::size_t NFeatures = dynamic_extent>
using BoxView = std::span<const Segment<T>, NFeatures>;

namespace detail {

template <typename T>
struct is_segment : std::false_type {};

template <typename Value>
struct is_segment<Segment<Value>> : std::true_type {};

}  // namespace detail

// A box as the distances accept it: a contiguous range of segments.
template <typename R>
concept box_range = std::ranges::contiguous_range<R> && std::ranges::sized_range<R> &&
                    detail::is_segment<std::ranges::range_value_t<R>>::value;

template <box_range B>
using box_value_t = typename std::ranges::range_value_t<B>::ValueType;

// The length of the box's diagonal, in the box's value type (rounded down for integral boxes).
template <box_range B>
constexpr auto box_diameter(const B& box) -> box_value_t<B> {
    using ValueType = box_value_t<B>;

    auto squared_extent = ValueType{};
    for (const auto& segment : box) {
        const auto extent =
            static_cast<ValueType>(segment.upper_bound()) - static_cast<ValueType>(segment.lower_bound());
        squared_extent += extent * extent;
    }
    return static_cast<ValueType>(std::sqrt(squared_extent));
}

// The squared gap between two boxes, 0 when they overlap.
template <box_range FirstBox, box_range SecondBox>
constexpr auto squared_min_distance(const FirstBox& first_box, const SecondBox& second_box) {
    using ValueType = std::common_type_t<box_value_t<FirstBox>, box_value_t<SecondBox>>;

    const auto  n_features = std::ranges::size(first_box);
    const auto* first      = std::ranges::data(first_box);
    const auto* second     = std::ranges::data(second_box);

    auto squared_distance = ValueType{};
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        const auto gap = min_distance(first[feature_index], second[feature_index]);
        squared_distance += static_cast<ValueType>(gap) * static_cast<ValueType>(gap);
    }
    return squared_distance;
}

// Whether the square of the box's Manhattan diameter fits the box's integral value type, the box grown to hold
// `point` first when one is given. An integral tree squares the Manhattan distance in its feature type, and every
// distance it computes between the box's samples, or from `point` to them, is at most that diameter. Measured in
// unsigned arithmetic, O(d).
template <box_range B, common::math::heuristics::features_range Point = std::span<const box_value_t<B>>>
requires std::is_integral_v<box_value_t<B>> constexpr auto squared_manhattan_diameter_fits(const B&     box,
                                                                                           const Point& point = Point{})
    -> bool {
    using ValueType = box_value_t<B>;

    const auto  n_features = std::ranges::size(box);
    const auto* segments   = std::ranges::data(box);
    const bool  has_point  = std::ranges::size(point) != 0;

    auto diameter = std::uintmax_t{0};
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        auto lower_bound = static_cast<ValueType>(segments[feature_index].lower_bound());
        auto upper_bound = static_cast<ValueType>(segments[feature_index].upper_bound());
        if (has_point) {
            const auto feature_value = static_cast<ValueType>(std::ranges::data(point)[feature_index]);
            lower_bound              = std::min(lower_bound, feature_value);
            upper_bound              = std::max(upper_bound, feature_value);
        }
        // the difference is exact modulo 2^N, and upper_bound >= lower_bound
        const auto extent = static_cast<std::uintmax_t>(upper_bound) - static_cast<std::uintmax_t>(lower_bound);

        if (diameter > std::numeric_limits<std::uintmax_t>::max() - extent) {
            return false;
        }
        diameter += extent;
    }
    const auto maximum = static_cast<std::uintmax_t>(std::numeric_limits<ValueType>::max());

    return diameter == 0 || diameter <= maximum / diameter;
}

// The squared distance from a point to the closest point of a box, 0 inside the box.
template <common::math::heuristics::features_range Point, box_range B>
constexpr auto squared_min_distance(const Point& point, const B& box) {
    using ValueType = std::common_type_t<std::ranges::range_value_t<Point>, box_value_t<B>>;

    const auto  n_features = std::ranges::size(point);
    const auto* features   = std::ranges::data(point);
    const auto* segments   = std::ranges::data(box);

    auto squared_distance = ValueType{};
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        const ValueType feature_value = static_cast<ValueType>(features[feature_index]);
        const ValueType lower_bound   = static_cast<ValueType>(segments[feature_index].lower_bound());
        const ValueType upper_bound   = static_cast<ValueType>(segments[feature_index].upper_bound());

        if (feature_value < lower_bound) {
            const auto gap = lower_bound - feature_value;
            squared_distance += gap * gap;

        } else if (upper_bound < feature_value) {
            const auto gap = feature_value - upper_bound;
            squared_distance += gap * gap;
        }
    }
    return squared_distance;
}

// ---------------------------------------------------------------------------------------------------------------
// Tight boxes around samples
// ---------------------------------------------------------------------------------------------------------------

namespace detail {

// Grows `segment` to the values of feature `feature_index` of the samples `sample_of` selects.
template <samples_view Samples, typename SampleSelection>
constexpr void widen_tight_segment(Segment<feature_type_t<Samples>>& segment,
                                   const Samples&                    samples,
                                   const SampleSelection&            sample_of,
                                   std::size_t                       n_positions,
                                   std::size_t                       feature_index) {
    for (std::size_t position = 0; position < n_positions; ++position) {
        const auto candidate = element(samples, sample_of(position), feature_index);

        if (candidate < segment.lower_bound()) {
            segment.update_lower_bound(candidate);
        }
        if (candidate > segment.upper_bound()) {
            segment.update_upper_bound(candidate);
        }
    }
}

template <typename T>
constexpr auto empty_segment() -> Segment<T> {
    return Segment<T>{std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest()};
}

template <samples_view Samples, typename SampleSelection>
constexpr auto make_tight_bound_from(const Samples&         samples,
                                     const SampleSelection& sample_of,
                                     std::size_t            n_positions) {
    using DataType = feature_type_t<Samples>;

    auto box = make_features_array<Segment<DataType>, static_n_features_v<Samples>>(n_features(samples));

    for (std::size_t feature_index = 0; feature_index < n_features(samples); ++feature_index) {
        box[feature_index] = empty_segment<DataType>();
        widen_tight_segment(box[feature_index], samples, sample_of, n_positions, feature_index);
    }
    return box;
}

}  // namespace detail

// The extent of feature `feature_index` over every sample.
template <samples_view Samples>
constexpr auto make_tight_segment(const Samples& samples, std::size_t feature_index) {
    auto segment = detail::empty_segment<feature_type_t<Samples>>();
    detail::widen_tight_segment(
        segment,
        samples,
        [](std::size_t position) { return position; },
        n_samples(samples),
        feature_index);
    return segment;
}

// The extent of feature `feature_index` over the samples `indices` lists.
template <indices_span Indices, samples_view Samples>
constexpr auto make_tight_segment(const Indices& indices, const Samples& samples, std::size_t feature_index) {
    auto segment = detail::empty_segment<feature_type_t<Samples>>();
    detail::widen_tight_segment(
        segment,
        samples,
        [&](std::size_t position) { return static_cast<std::size_t>(indices[position]); },
        indices.size(),
        feature_index);
    return segment;
}

// The tightest box around every sample, a `Box<T, NFeatures>` with the view's feature extent.
template <samples_view Samples>
constexpr auto make_tight_bound(const Samples& samples) {
    return detail::make_tight_bound_from(samples, [](std::size_t position) { return position; }, n_samples(samples));
}

// The tightest box around the samples `indices` lists.
template <indices_span Indices, samples_view Samples>
constexpr auto make_tight_bound(const Indices& indices, const Samples& samples) {
    return detail::make_tight_bound_from(
        samples,
        [&](std::size_t position) { return static_cast<std::size_t>(indices[position]); },
        indices.size());
}

}  // namespace ffcl::datastruct::bounds
