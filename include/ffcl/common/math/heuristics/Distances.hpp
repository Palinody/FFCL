#pragma once

#include "ffcl/common/Utils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ffcl::common::math::heuristics {

template <typename FeaturesIterator>
auto squared_euclidean_distance_from_origin(const FeaturesIterator& features_range_first,
                                            const FeaturesIterator& features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>()) {
    static_assert(std::is_floating_point_v<typename std::iterator_traits<FeaturesIterator>::value_type>,
                  "Input must be float.");

    using ResultType = decltype(std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>() *
                                std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>());

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return feature_value * feature_value; });
}

template <typename Iterator>
constexpr bool is_random_access_iterator_v =
    std::is_base_of_v<std::random_access_iterator_tag, typename std::iterator_traits<Iterator>::iterator_category>;

// The unrolled squared Euclidean sum, templated on the number of features. Zero means "decided at run
// time", as everywhere else in the library, and then the range length is used.
//
// The summation order is the one the switch below has always used, so results stay bit-identical: a
// single square for one feature, a left fold of `std::fma` for two and three, and two independent pairs
// added together for four, which lets the two dependency chains overlap.
template <std::size_t NFeatures, typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto squared_euclidean_distance_n(const LeftFeaturesIterator&  left_features_range_first,
                                  const LeftFeaturesIterator&  left_features_range_last,
                                  const RightFeaturesIterator& right_features_range_first,
                                  const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
    static_assert(std::is_floating_point_v<typename std::iterator_traits<LeftFeaturesIterator>::value_type>,
                  "Input1 must be float.");
    static_assert(std::is_floating_point_v<typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Input2 must be float.");
    static_assert(is_random_access_iterator_v<LeftFeaturesIterator>, "Input1 must be a random access iterator.");
    static_assert(is_random_access_iterator_v<RightFeaturesIterator>, "Input2 must be a random access iterator.");

    using ResultType = decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>());

    // Each squared difference is folded in with `std::fma`, so it is added to the running sum with a
    // single rounding instead of two.
    const auto squared_difference = [](const auto& lhs, const auto& rhs) {
        const auto difference = lhs - rhs;
        return difference * difference;
    };
    const auto fold_in = [](const auto& lhs, const auto& rhs, const auto& sum) {
        const auto difference = lhs - rhs;
        return std::fma(difference, difference, sum);
    };

    if constexpr (NFeatures == 0) {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        return std::transform_reduce(left_features_range_first,
                                     left_features_range_last,
                                     right_features_range_first,
                                     static_cast<ResultType>(0),
                                     std::plus<>(),
                                     squared_difference);

    } else if constexpr (NFeatures == 1) {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        return static_cast<ResultType>(squared_difference(left_features_range_first[0], right_features_range_first[0]));

    } else if constexpr (NFeatures == 4) {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        // two pairs, each folded into itself, then the pair sums added
        const auto first_pair =
            fold_in(left_features_range_first[1],
                    right_features_range_first[1],
                    squared_difference(left_features_range_first[0], right_features_range_first[0]));
        const auto second_pair =
            fold_in(left_features_range_first[3],
                    right_features_range_first[3],
                    squared_difference(left_features_range_first[2], right_features_range_first[2]));
        return static_cast<ResultType>(first_pair + second_pair);

    } else if constexpr (NFeatures == 2) {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        return static_cast<ResultType>(
            fold_in(left_features_range_first[1],
                    right_features_range_first[1],
                    squared_difference(left_features_range_first[0], right_features_range_first[0])));

    } else if constexpr (NFeatures == 3) {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        return static_cast<ResultType>(
            fold_in(left_features_range_first[2],
                    right_features_range_first[2],
                    fold_in(left_features_range_first[1],
                            right_features_range_first[1],
                            squared_difference(left_features_range_first[0], right_features_range_first[0]))));

    } else {
        common::ignore_parameters(left_features_range_last, right_features_range_last);

        // Above four features the fold is the run-time kernel's own: the same `transform_reduce` over the
        // same `squared_difference`, only with the length known at compile time so the loop is unrolled
        // and the two pointers stay in registers. Writing it as a plain `fma` fold instead would change
        // the summation order and with it the last bits of every distance.
        return std::transform_reduce(left_features_range_first,
                                     left_features_range_first + NFeatures,
                                     right_features_range_first,
                                     static_cast<ResultType>(0),
                                     std::plus<>(),
                                     squared_difference);
    }
}

// Squared Euclidean distance. The one to four feature cases are written out: a reduction over a runtime
// length goes through a vector loop that every 2-D distance would otherwise pay for, and the searches take
// one distance per candidate.
//
// The dispatch is a comparison chain, not a `switch`: with the five dense cases a switch compiles to a jump
// table, and the indirect jump in the per-candidate loop measured 8% slower on 3-D kNN than the two
// predictable comparisons this chain needs. The cases are ordered by how often the searches hit them.
template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto squared_euclidean_distance(const LeftFeaturesIterator&  left_features_range_first,
                                const LeftFeaturesIterator&  left_features_range_last,
                                const RightFeaturesIterator& right_features_range_first,
                                const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
    const auto n_features = std::distance(left_features_range_first, left_features_range_last);

    if (n_features == 2) {
        return squared_euclidean_distance_n<2>(left_features_range_first,
                                               left_features_range_last,
                                               right_features_range_first,
                                               right_features_range_last);
    }
    if (n_features == 3) {
        return squared_euclidean_distance_n<3>(left_features_range_first,
                                               left_features_range_last,
                                               right_features_range_first,
                                               right_features_range_last);
    }
    if (n_features == 4) {
        return squared_euclidean_distance_n<4>(left_features_range_first,
                                               left_features_range_last,
                                               right_features_range_first,
                                               right_features_range_last);
    }
    if (n_features == 1) {
        return squared_euclidean_distance_n<1>(left_features_range_first,
                                               left_features_range_last,
                                               right_features_range_first,
                                               right_features_range_last);
    }
    return squared_euclidean_distance_n<0>(left_features_range_first,
                                           left_features_range_last,
                                           right_features_range_first,
                                           right_features_range_last);
}

template <typename FeaturesIterator>
auto euclidean_distance_from_origin(const FeaturesIterator& features_range_first,
                                    const FeaturesIterator& features_range_last) {
    return std::sqrt(squared_euclidean_distance_from_origin(features_range_first, features_range_last));
}

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto euclidean_distance(const LeftFeaturesIterator&  left_features_range_first,
                        const LeftFeaturesIterator&  left_features_range_last,
                        const RightFeaturesIterator& right_features_range_first,
                        const RightFeaturesIterator& right_features_range_last) {
    return std::sqrt(squared_euclidean_distance(left_features_range_first,
                                                left_features_range_last,
                                                right_features_range_first,
                                                right_features_range_last));
}

// The result type is the feature type itself, not a reference to a temporary: the previous
// `decltype(std::declval<T>())` spelling deduced `T&&` and returned a dangling reference.
template <typename FeaturesIterator>
auto manhattan_distance_from_origin(const FeaturesIterator& features_range_first,
                                    const FeaturesIterator& features_range_last) ->
    typename std::iterator_traits<FeaturesIterator>::value_type {
    static_assert(std::is_signed<typename std::iterator_traits<FeaturesIterator>::value_type>::value,
                  "Input must be signed.");

    using ResultType = typename std::iterator_traits<FeaturesIterator>::value_type;

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return std::abs(feature_value); });
}

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto manhattan_distance(const LeftFeaturesIterator&  left_features_range_first,
                        const LeftFeaturesIterator&  left_features_range_last,
                        const RightFeaturesIterator& right_features_range_first,
                        const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
    static_assert(std::is_signed<typename std::iterator_traits<LeftFeaturesIterator>::value_type>::value,
                  "Input1 must be signed.");
    static_assert(std::is_signed<typename std::iterator_traits<RightFeaturesIterator>::value_type>::value,
                  "Input2 must be signed.");

    using ResultType = decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>());

    common::ignore_parameters(right_features_range_last);

    return std::transform_reduce(left_features_range_first,
                                 left_features_range_last,
                                 right_features_range_first,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& lhs, const auto& rhs) { return std::abs(lhs - rhs); });
}

// The unsigned Manhattan distance from the origin. It asserted a *signed* input, so it did not compile
// for the unsigned data it is meant for.
template <typename FeaturesIterator>
auto unsigned_manhattan_distance_from_origin(const FeaturesIterator& features_range_first,
                                             const FeaturesIterator& features_range_last) ->
    typename std::iterator_traits<FeaturesIterator>::value_type {
    static_assert(std::is_unsigned<typename std::iterator_traits<FeaturesIterator>::value_type>::value,
                  "Input must be unsigned.");

    using ResultType = typename std::iterator_traits<FeaturesIterator>::value_type;

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return feature_value; });
}

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto unsigned_manhattan_distance(const LeftFeaturesIterator&  left_features_range_first,
                                 const LeftFeaturesIterator&  left_features_range_last,
                                 const RightFeaturesIterator& right_features_range_first,
                                 const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() -
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
    static_assert(std::is_unsigned_v<typename std::iterator_traits<LeftFeaturesIterator>::value_type>,
                  "Input1 must be unsigned integer.");
    static_assert(std::is_unsigned_v<typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Input2 must be unsigned integer.");

    using ResultType = decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() -
                                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>());

    common::ignore_parameters(right_features_range_last);

    return std::transform_reduce(left_features_range_first,
                                 left_features_range_last,
                                 right_features_range_first,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& lhs, const auto& rhs) { return lhs > rhs ? lhs - rhs : rhs - lhs; });
}

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto cosine_similarity(const LeftFeaturesIterator&  left_features_range_first,
                       const LeftFeaturesIterator&  left_features_range_last,
                       const RightFeaturesIterator& right_features_range_first,
                       const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
    static_assert(std::is_floating_point_v<typename std::iterator_traits<LeftFeaturesIterator>::value_type>,
                  "Input1 must be float.");
    static_assert(std::is_floating_point_v<typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Input2 must be float.");

    using ResultType = decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>());

    const ResultType dot_product = std::inner_product(left_features_range_first,
                                                      left_features_range_last,
                                                      right_features_range_first,
                                                      static_cast<ResultType>(0));

    const ResultType magnitude_1 = std::sqrt(std::inner_product(left_features_range_first,
                                                                left_features_range_last,
                                                                left_features_range_first,
                                                                static_cast<ResultType>(0)));

    const ResultType magnitude_2 = std::sqrt(std::inner_product(right_features_range_first,
                                                                right_features_range_last,
                                                                right_features_range_first,
                                                                static_cast<ResultType>(0)));
    // returns "infinity" if the denominator is zero
    return division(dot_product, magnitude_1 * magnitude_2, infinity<ResultType>());
}

// Iterative with two matrix rows https://en.wikipedia.org/wiki/Levenshtein_distance
template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto levenshtein_distance(const LeftFeaturesIterator&  left_features_range_first,
                          const LeftFeaturesIterator&  left_features_range_last,
                          const RightFeaturesIterator& right_features_range_first,
                          const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
    static_assert(std::is_integral_v<typename std::iterator_traits<LeftFeaturesIterator>::value_type>,
                  "Input1 must be integral.");
    static_assert(std::is_integral_v<typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Input2 must be integral.");

    using IntegralCostType = decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                                      std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>());

    const std::size_t n_features_left  = std::distance(left_features_range_first, left_features_range_last);
    const std::size_t n_features_right = std::distance(right_features_range_first, right_features_range_last);

    std::vector<IntegralCostType> previous_buffer(n_features_right + 1);
    std::vector<IntegralCostType> current_buffer(n_features_right + 1);

    std::iota(previous_buffer.begin(), previous_buffer.end(), static_cast<IntegralCostType>(0));

    for (std::size_t feature_index_left = 0; feature_index_left < n_features_left; ++feature_index_left) {
        current_buffer[0] = feature_index_left + 1;

        for (std::size_t feature_index_right = 0; feature_index_right < n_features_right; ++feature_index_right) {
            const IntegralCostType deletion_cost = previous_buffer[feature_index_right + 1] + 1;

            const IntegralCostType insertion_cost = current_buffer[feature_index_right] + 1;

            const IntegralCostType substitution_cost =
                left_features_range_first[feature_index_left] == right_features_range_first[feature_index_right]
                    ? previous_buffer[feature_index_right]
                    : previous_buffer[feature_index_right] + 1;

            current_buffer[feature_index_right + 1] = std::min({deletion_cost, insertion_cost, substitution_cost});
        }
        std::swap(previous_buffer, current_buffer);
    }
    return previous_buffer[n_features_right];
}

// The squared form of `auto_distance`: what the search buffers rank candidates by. Squaring is
// monotone, so a candidate can be rejected on this value before any square root is taken. For integral
// features `auto_distance` is the Manhattan distance and this is its square, computed in the feature
// type: the caller guarantees that it fits (for `int`, a Manhattan distance of at most 46 340). With
// `FFCL_VALIDATE_INPUT` on, the `KDTree` constructor checks it once for every pair of its samples by
// bounding the squared Manhattan diameter of their box.
template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto squared_auto_distance(const LeftFeaturesIterator&  left_features_range_first,
                           const LeftFeaturesIterator&  left_features_range_last,
                           const RightFeaturesIterator& right_features_range_first,
                           const RightFeaturesIterator& right_features_range_last) {
    using FeatureType = typename std::iterator_traits<LeftFeaturesIterator>::value_type;

    static_assert(std::is_same_v<FeatureType, typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Both feature ranges must hold the same type.");

    if constexpr (std::is_floating_point_v<FeatureType>) {
        return squared_euclidean_distance(left_features_range_first,
                                          left_features_range_last,
                                          right_features_range_first,
                                          right_features_range_last);

    } else if constexpr (std::is_signed_v<FeatureType>) {
        const auto distance = manhattan_distance(left_features_range_first,
                                                 left_features_range_last,
                                                 right_features_range_first,
                                                 right_features_range_last);
        return distance * distance;

    } else {
        const auto distance = unsigned_manhattan_distance(left_features_range_first,
                                                          left_features_range_last,
                                                          right_features_range_first,
                                                          right_features_range_last);
        return distance * distance;
    }
}

// HDBSCAN's mutual reachability: the largest of the distance and the two core distances. It is what the
// Boruvka steps and the edge buffers rank candidates by.
//
// The same formula works on squared distances and on lower bounds, because the largest of three values is
// monotone in each of them, so every call site can use it without converting first.
template <typename DistanceType>
auto mutual_reachability_distance(const DistanceType& distance,
                                  const DistanceType& left_core_distance,
                                  const DistanceType& right_core_distance) -> DistanceType {
    return std::max(distance, std::max(left_core_distance, right_core_distance));
}

// The same with the number of features fixed at compile time, for the callers that walk a leaf and know
// the feature count once per scan rather than once per candidate. The metric follows the feature type,
// exactly as `squared_auto_distance` does: Euclidean for floating point features, the squared Manhattan
// distance for integral ones.
template <std::size_t NFeatures, typename ResultType, typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto squared_auto_distance_n(const LeftFeaturesIterator&  left_features_range_first,
                             const RightFeaturesIterator& right_features_range_first) -> ResultType {
    using FeatureType = typename std::iterator_traits<LeftFeaturesIterator>::value_type;

    static_assert(NFeatures > 0, "a static dimension must be at least 1");
    static_assert(std::is_same_v<FeatureType, typename std::iterator_traits<RightFeaturesIterator>::value_type>,
                  "Both feature ranges must hold the same type.");

    if constexpr (std::is_floating_point_v<FeatureType>) {
        return static_cast<ResultType>(squared_euclidean_distance_n<NFeatures>(left_features_range_first,
                                                                               left_features_range_first + NFeatures,
                                                                               right_features_range_first,
                                                                               right_features_range_first + NFeatures));
    } else {
        auto distance = ResultType{};

        for (std::size_t feature_index = 0; feature_index < NFeatures; ++feature_index) {
            if constexpr (std::is_signed_v<FeatureType>) {
                distance += static_cast<ResultType>(
                    std::abs(left_features_range_first[feature_index] - right_features_range_first[feature_index]));
            } else {
                distance += left_features_range_first[feature_index] > right_features_range_first[feature_index]
                                ? left_features_range_first[feature_index] - right_features_range_first[feature_index]
                                : right_features_range_first[feature_index] - left_features_range_first[feature_index];
            }
        }
        return static_cast<ResultType>(distance * distance);
    }
}

// Inverse of `squared_auto_distance`: the distance a caller reports, which is the Euclidean one for
// floating-point features.
template <typename DistanceType>
auto distance_from_squared(const DistanceType& squared_distance) {
    if constexpr (std::is_floating_point_v<DistanceType>) {
        return std::sqrt(squared_distance);

    } else {
        return static_cast<DistanceType>(std::sqrt(static_cast<double>(squared_distance)));
    }
}

template <typename FeaturesIterator>
auto auto_distance_from_origin(const FeaturesIterator& features_range_first,
                               const FeaturesIterator& features_range_last) {
    using FeatureType = typename std::iterator_traits<FeaturesIterator>::value_type;

    if constexpr (std::is_floating_point_v<FeatureType>) {
        return euclidean_distance_from_origin(features_range_first, features_range_last);

    } else if constexpr (std::is_signed_v<FeatureType>) {
        return manhattan_distance_from_origin(features_range_first, features_range_last);

    } else if constexpr (std::is_unsigned_v<FeatureType>) {
        return unsigned_manhattan_distance_from_origin(features_range_first, features_range_last);

    } else {
#if defined(VERBOSE) && VERBOSE == true
        std::cout << "[WARN] requested type for auto_distance not handled. Using default: euclidean.\n";
#endif
        return euclidean_distance_from_origin(features_range_first, features_range_last);
    }
}

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto auto_distance(const LeftFeaturesIterator&  left_features_range_first,
                   const LeftFeaturesIterator&  left_features_range_last,
                   const RightFeaturesIterator& right_features_range_first,
                   const RightFeaturesIterator& right_features_range_last) {
    using FeatureType1 = typename std::iterator_traits<LeftFeaturesIterator>::value_type;
    using FeatureType2 = typename std::iterator_traits<RightFeaturesIterator>::value_type;

    // The feature types must be the same for the auto_distance function since its only be used for practicality
    // purposes for now. Each function is compatible with different types.
    static_assert(std::is_same_v<FeatureType1, FeatureType2>);

    if constexpr (std::is_floating_point_v<FeatureType1>) {
        return euclidean_distance(left_features_range_first,
                                  left_features_range_last,
                                  right_features_range_first,
                                  right_features_range_last);

    } else if constexpr (std::is_signed_v<FeatureType1>) {
        return manhattan_distance(left_features_range_first,
                                  left_features_range_last,
                                  right_features_range_first,
                                  right_features_range_last);

    } else if constexpr (std::is_unsigned_v<FeatureType1>) {
        return unsigned_manhattan_distance(left_features_range_first,
                                           left_features_range_last,
                                           right_features_range_first,
                                           right_features_range_last);

    } else {
#if defined(VERBOSE) && VERBOSE == true
        std::cout << "[WARN] requested type for auto_distance not handled. Using default: euclidean.\n";
#endif
        return euclidean_distance(left_features_range_first,
                                  left_features_range_last,
                                  right_features_range_first,
                                  right_features_range_last);
    }
}

}  // namespace ffcl::common::math::heuristics