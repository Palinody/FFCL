#pragma once

// Distances between two samples, or between a sample and the origin.
//
// Every function takes the features as contiguous ranges: a row of a samples view
// (`std::span<const T, NFeatures>`), a `std::array`, a `std::vector`, ... When a range has a static extent
// (a row of a view whose feature count is a compile-time constant, a `std::array`), the unrolled kernel for
// that count is chosen at compile time. Otherwise the count is read at run time and dispatched with a short
// comparison chain.

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/common/math/Infinity.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

namespace ffcl::common::math::heuristics {

// A sample's features, as the distance functions accept them.
template <typename R>
concept features_range =
    std::ranges::contiguous_range<R> && std::ranges::sized_range<R> && feature_value<std::ranges::range_value_t<R>>;

namespace detail {

// The static extent `std::span` deduces for a range: the array size of a `std::array`, the extent of a
// `std::span`, `dynamic_extent` for everything else.
template <typename R>
inline constexpr std::size_t static_extent_v = decltype(std::span(std::declval<R&>()))::extent;

// The static extent shared by two ranges, or `dynamic_extent` when neither has one.
template <typename L, typename R>
inline constexpr std::size_t common_static_extent_v =
    static_extent_v<L> != dynamic_extent ? static_extent_v<L> : static_extent_v<R>;

template <typename L, typename R>
inline constexpr bool extents_agree_v = static_extent_v<L> == dynamic_extent || static_extent_v<R> == dynamic_extent ||
                                        static_extent_v<L> == static_extent_v<R>;

template <typename R>
using value_t = std::ranges::range_value_t<R>;

// The squared Euclidean sum of `n_features` features, unrolled for a compile-time count of one to four.
//
// The summation order is the one FFCL has always used, so the results are bit-identical whichever way the
// count is known: one squared difference for one feature, a left fold of `std::fma` for two and three, two
// independent pairs added together for four (the two dependency chains overlap), and a plain reduction for any
// other count.
template <std::size_t NFeatures, typename T>
constexpr auto squared_euclidean_kernel(const T* lhs, const T* rhs, std::size_t n_features) -> T {
    const auto squared_difference = [](const T& left, const T& right) {
        const auto difference = left - right;
        return difference * difference;
    };
    // each squared difference is folded in with a single rounding instead of two
    const auto fold_in = [](const T& left, const T& right, const T& sum) {
        const auto difference = left - right;
        return std::fma(difference, difference, sum);
    };

    if constexpr (NFeatures == 1) {
        return squared_difference(lhs[0], rhs[0]);

    } else if constexpr (NFeatures == 2) {
        return fold_in(lhs[1], rhs[1], squared_difference(lhs[0], rhs[0]));

    } else if constexpr (NFeatures == 3) {
        return fold_in(lhs[2], rhs[2], fold_in(lhs[1], rhs[1], squared_difference(lhs[0], rhs[0])));

    } else if constexpr (NFeatures == 4) {
        const auto first_pair  = fold_in(lhs[1], rhs[1], squared_difference(lhs[0], rhs[0]));
        const auto second_pair = fold_in(lhs[3], rhs[3], squared_difference(lhs[2], rhs[2]));
        return first_pair + second_pair;

    } else {
        const auto count = NFeatures == dynamic_extent ? n_features : NFeatures;

        return std::transform_reduce(lhs, lhs + count, rhs, static_cast<T>(0), std::plus<>(), squared_difference);
    }
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------
// Euclidean (floating point features)
// ---------------------------------------------------------------------------------------------------------------

template <features_range R>
requires floating_feature_value<detail::value_t<R>> constexpr auto squared_euclidean_distance_from_origin(
    const R& features) -> detail::value_t<R> {
    using T = detail::value_t<R>;

    return std::transform_reduce(std::ranges::begin(features),
                                 std::ranges::end(features),
                                 static_cast<T>(0),
                                 std::plus<>(),
                                 [](const T& value) { return value * value; });
}

// The unrolled squared Euclidean sum of a compile-time feature count, for a caller that already holds the
// two pointers (the search buffers' leaf scan, which works on a flat buffer).
template <std::size_t NFeatures, typename T>
requires floating_feature_value<T> constexpr auto squared_euclidean_distance_n(const T* lhs, const T* rhs) -> T {
    return detail::squared_euclidean_kernel<NFeatures>(lhs, rhs, NFeatures);
}

// The squared Euclidean distance. A static extent on either side picks the unrolled kernel at compile time.
// With a run-time count the dispatch is a comparison chain, not a `switch`: the five dense cases compile a
// switch to a jump table, and the indirect jump in a per-candidate loop measured 8% slower on 3-D kNN than
// the two predictable comparisons this chain needs. The cases are ordered by how often the searches hit
// them.
template <features_range L, features_range R>
requires floating_feature_value<detail::value_t<L>>&&
         std::same_as<detail::value_t<L>, detail::value_t<R>> constexpr auto
         squared_euclidean_distance(const L& lhs, const R& rhs) -> detail::value_t<L> {
    static_assert(detail::extents_agree_v<L, R>, "squared_euclidean_distance: the two static extents differ.");

    constexpr auto kNFeatures = detail::common_static_extent_v<L, R>;

    const auto* left  = std::ranges::data(lhs);
    const auto* right = std::ranges::data(rhs);

    if constexpr (kNFeatures != dynamic_extent) {
        return detail::squared_euclidean_kernel<kNFeatures>(left, right, kNFeatures);
    } else {
        const auto n_features = std::ranges::size(lhs);

        if (n_features == 2) {
            return detail::squared_euclidean_kernel<2>(left, right, 2);
        }
        if (n_features == 3) {
            return detail::squared_euclidean_kernel<3>(left, right, 3);
        }
        if (n_features == 4) {
            return detail::squared_euclidean_kernel<4>(left, right, 4);
        }
        if (n_features == 1) {
            return detail::squared_euclidean_kernel<1>(left, right, 1);
        }
        return detail::squared_euclidean_kernel<dynamic_extent>(left, right, n_features);
    }
}

template <features_range R>
requires floating_feature_value<detail::value_t<R>> auto euclidean_distance_from_origin(const R& features) {
    return std::sqrt(squared_euclidean_distance_from_origin(features));
}

template <features_range L, features_range R>
requires floating_feature_value<detail::value_t<L>>&& std::same_as<detail::value_t<L>, detail::value_t<R>> auto
euclidean_distance(const L& lhs, const R& rhs) {
    return std::sqrt(squared_euclidean_distance(lhs, rhs));
}

// ---------------------------------------------------------------------------------------------------------------
// Manhattan (signed integral or floating point features) and unsigned Manhattan
// ---------------------------------------------------------------------------------------------------------------

template <features_range R>
requires std::is_signed_v<detail::value_t<R>> constexpr auto manhattan_distance_from_origin(const R& features)
    -> detail::value_t<R> {
    using T = detail::value_t<R>;

    return std::transform_reduce(std::ranges::begin(features),
                                 std::ranges::end(features),
                                 static_cast<T>(0),
                                 std::plus<>(),
                                 [](const T& value) -> T { return std::abs(value); });
}

template <features_range L, features_range R>
requires std::is_signed_v<detail::value_t<L>>&& std::same_as<detail::value_t<L>, detail::value_t<R>> constexpr auto
manhattan_distance(const L& lhs, const R& rhs) {
    static_assert(detail::extents_agree_v<L, R>, "manhattan_distance: the two static extents differ.");

    using T          = detail::value_t<L>;
    using ResultType = decltype(std::declval<T>() + std::declval<T>());

    return std::transform_reduce(std::ranges::begin(lhs),
                                 std::ranges::end(lhs),
                                 std::ranges::begin(rhs),
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const T& left, const T& right) -> ResultType { return std::abs(left - right); });
}

template <features_range R>
requires std::is_unsigned_v<detail::value_t<R>> constexpr auto unsigned_manhattan_distance_from_origin(
    const R& features) -> detail::value_t<R> {
    using T = detail::value_t<R>;

    return std::reduce(std::ranges::begin(features), std::ranges::end(features), static_cast<T>(0));
}

template <features_range L, features_range R>
requires std::is_unsigned_v<detail::value_t<L>>&& std::same_as<detail::value_t<L>, detail::value_t<R>> constexpr auto
unsigned_manhattan_distance(const L& lhs, const R& rhs) {
    static_assert(detail::extents_agree_v<L, R>, "unsigned_manhattan_distance: the two static extents differ.");

    using T          = detail::value_t<L>;
    using ResultType = decltype(std::declval<T>() - std::declval<T>());

    return std::transform_reduce(
        std::ranges::begin(lhs),
        std::ranges::end(lhs),
        std::ranges::begin(rhs),
        static_cast<ResultType>(0),
        std::plus<>(),
        [](const T& left, const T& right) -> ResultType { return left > right ? left - right : right - left; });
}

// ---------------------------------------------------------------------------------------------------------------
// Other metrics
// ---------------------------------------------------------------------------------------------------------------

// Returns infinity when one of the two vectors is zero.
template <features_range L, features_range R>
requires floating_feature_value<detail::value_t<L>>&& std::same_as<detail::value_t<L>, detail::value_t<R>> auto
cosine_similarity(const L& lhs, const R& rhs) -> detail::value_t<L> {
    using T = detail::value_t<L>;

    const auto left_first  = std::ranges::begin(lhs);
    const auto left_last   = std::ranges::end(lhs);
    const auto right_first = std::ranges::begin(rhs);
    const auto right_last  = std::ranges::end(rhs);

    const T dot_product = std::inner_product(left_first, left_last, right_first, static_cast<T>(0));
    const T magnitude_1 = std::sqrt(std::inner_product(left_first, left_last, left_first, static_cast<T>(0)));
    const T magnitude_2 = std::sqrt(std::inner_product(right_first, right_last, right_first, static_cast<T>(0)));

    return division(dot_product, magnitude_1 * magnitude_2, infinity<T>());
}

// Iterative with two matrix rows https://en.wikipedia.org/wiki/Levenshtein_distance
template <features_range L, features_range R>
requires std::integral<detail::value_t<L>>&& std::integral<detail::value_t<R>> auto levenshtein_distance(const L& lhs,
                                                                                                         const R& rhs) {
    using CostType = decltype(std::declval<detail::value_t<L>>() + std::declval<detail::value_t<R>>());

    const std::size_t n_features_left  = std::ranges::size(lhs);
    const std::size_t n_features_right = std::ranges::size(rhs);
    const auto*       left             = std::ranges::data(lhs);
    const auto*       right            = std::ranges::data(rhs);

    auto previous_buffer = std::vector<CostType>(n_features_right + 1);
    auto current_buffer  = std::vector<CostType>(n_features_right + 1);

    std::iota(previous_buffer.begin(), previous_buffer.end(), static_cast<CostType>(0));

    for (std::size_t feature_index_left = 0; feature_index_left < n_features_left; ++feature_index_left) {
        current_buffer[0] = static_cast<CostType>(feature_index_left + 1);

        for (std::size_t feature_index_right = 0; feature_index_right < n_features_right; ++feature_index_right) {
            const CostType deletion_cost     = previous_buffer[feature_index_right + 1] + 1;
            const CostType insertion_cost    = current_buffer[feature_index_right] + 1;
            const CostType substitution_cost = left[feature_index_left] == right[feature_index_right]
                                                   ? previous_buffer[feature_index_right]
                                                   : previous_buffer[feature_index_right] + 1;

            current_buffer[feature_index_right + 1] = std::min({deletion_cost, insertion_cost, substitution_cost});
        }
        std::swap(previous_buffer, current_buffer);
    }
    return previous_buffer[n_features_right];
}

// ---------------------------------------------------------------------------------------------------------------
// The metric that follows the feature type
// ---------------------------------------------------------------------------------------------------------------

// The squared form of `auto_distance`: what the search buffers rank candidates by. Squaring is monotone, so a
// candidate can be rejected on this value before any square root is taken. For integral features
// `auto_distance` is the Manhattan distance and this is its square.
template <features_range L, features_range R>
requires std::same_as<detail::value_t<L>, detail::value_t<R>> constexpr auto squared_auto_distance(const L& lhs,
                                                                                                   const R& rhs) {
    using T = detail::value_t<L>;

    if constexpr (std::is_floating_point_v<T>) {
        return squared_euclidean_distance(lhs, rhs);

    } else if constexpr (std::is_signed_v<T>) {
        const auto distance = manhattan_distance(lhs, rhs);
        return distance * distance;

    } else {
        const auto distance = unsigned_manhattan_distance(lhs, rhs);
        return distance * distance;
    }
}

// Euclidean for floating point features, Manhattan for signed ones, unsigned Manhattan for unsigned ones.
template <features_range L, features_range R>
requires std::same_as<detail::value_t<L>, detail::value_t<R>> auto auto_distance(const L& lhs, const R& rhs) {
    using T = detail::value_t<L>;

    if constexpr (std::is_floating_point_v<T>) {
        return euclidean_distance(lhs, rhs);

    } else if constexpr (std::is_signed_v<T>) {
        return manhattan_distance(lhs, rhs);

    } else {
        return unsigned_manhattan_distance(lhs, rhs);
    }
}

template <features_range R>
auto auto_distance_from_origin(const R& features) {
    using T = detail::value_t<R>;

    if constexpr (std::is_floating_point_v<T>) {
        return euclidean_distance_from_origin(features);

    } else if constexpr (std::is_signed_v<T>) {
        return manhattan_distance_from_origin(features);

    } else {
        return unsigned_manhattan_distance_from_origin(features);
    }
}

// Inverse of `squared_auto_distance`: the distance a caller reports.
template <typename DistanceType>
requires feature_value<DistanceType> auto distance_from_squared(const DistanceType& squared_distance) {
    if constexpr (std::is_floating_point_v<DistanceType>) {
        return std::sqrt(squared_distance);

    } else {
        return static_cast<DistanceType>(std::sqrt(static_cast<double>(squared_distance)));
    }
}

// HDBSCAN's mutual reachability: the largest of the distance and the two core distances. It is what the
// Boruvka steps and the edge buffers rank candidates by.
//
// The same formula works on squared distances and on lower bounds, because the largest of three values is
// monotone in each of them, so every call site can use it without converting first.
template <typename DistanceType>
requires feature_value<DistanceType> constexpr auto mutual_reachability_distance(
    const DistanceType& distance,
    const DistanceType& left_core_distance,
    const DistanceType& right_core_distance) -> DistanceType {
    return std::max(distance, std::max(left_core_distance, right_core_distance));
}

}  // namespace ffcl::common::math::heuristics
