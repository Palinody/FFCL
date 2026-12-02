#pragma once

#include "ffcl/common/Constraints.hpp"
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

template <floating_features_iterator FeaturesIterator>
auto squared_euclidean_distance_from_origin(const FeaturesIterator& features_range_first,
                                            const FeaturesIterator& features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>()) {
    using ResultType = decltype(std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>() *
                                std::declval<typename std::iterator_traits<FeaturesIterator>::value_type>());

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return feature_value * feature_value; });
}

// The unrolled squared Euclidean sum, templated on the number of features. Zero means "decided at run
// time", as everywhere else in the library, and then the range length is used.
//
// The summation order is the one the switch below has always used, so results stay bit-identical: a
// left fold of `std::fma` for one to three features, and two independent pairs added together for four,
// which lets the two dependency chains overlap.
template <std::size_t NFeatures, floating_features_iterator LeftFeaturesIterator, floating_features_iterator RightFeaturesIterator>
auto squared_euclidean_distance_n(const LeftFeaturesIterator&  left_features_range_first,
                                  const LeftFeaturesIterator&  left_features_range_last,
                                  const RightFeaturesIterator& right_features_range_first,
                                  const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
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

        auto sum = squared_difference(left_features_range_first[0], right_features_range_first[0]);
        for (std::size_t feature_index = 1; feature_index < NFeatures; ++feature_index) {
            sum = fold_in(left_features_range_first[feature_index], right_features_range_first[feature_index], sum);
        }
        return static_cast<ResultType>(sum);
    }
}

// Squared Euclidean distance. The one to four feature cases are written out: a reduction over a runtime
// length goes through a vector loop that every 2-D distance would otherwise pay for, and the searches take
// one distance per candidate.
//
// The dispatch is a comparison chain, not a `switch`: with the five dense cases a switch compiles to a jump
// table, and the indirect jump in the per-candidate loop measured 8% slower on 3-D kNN than the two
// predictable comparisons this chain needs. The cases are ordered by how often the searches hit them.
template <floating_features_iterator LeftFeaturesIterator, floating_features_iterator RightFeaturesIterator>
auto squared_euclidean_distance(const LeftFeaturesIterator&  left_features_range_first,
                                const LeftFeaturesIterator&  left_features_range_last,
                                const RightFeaturesIterator& right_features_range_first,
                                const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
    const auto n_features = std::distance(left_features_range_first, left_features_range_last);

    if (n_features == 2) {
        return squared_euclidean_distance_n<2>(
            left_features_range_first, left_features_range_last, right_features_range_first, right_features_range_last);
    }
    if (n_features == 3) {
        return squared_euclidean_distance_n<3>(
            left_features_range_first, left_features_range_last, right_features_range_first, right_features_range_last);
    }
    if (n_features == 4) {
        return squared_euclidean_distance_n<4>(
            left_features_range_first, left_features_range_last, right_features_range_first, right_features_range_last);
    }
    if (n_features == 1) {
        return squared_euclidean_distance_n<1>(
            left_features_range_first, left_features_range_last, right_features_range_first, right_features_range_last);
    }
    return squared_euclidean_distance_n<0>(
        left_features_range_first, left_features_range_last, right_features_range_first, right_features_range_last);
}

template <floating_features_iterator FeaturesIterator>
auto euclidean_distance_from_origin(const FeaturesIterator& features_range_first,
                                    const FeaturesIterator& features_range_last) {
    return std::sqrt(squared_euclidean_distance_from_origin(features_range_first, features_range_last));
}

template <floating_features_iterator LeftFeaturesIterator, floating_features_iterator RightFeaturesIterator>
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
template <signed_features_iterator FeaturesIterator>
auto manhattan_distance_from_origin(const FeaturesIterator& features_range_first,
                                    const FeaturesIterator& features_range_last)
    -> typename std::iterator_traits<FeaturesIterator>::value_type {
    using ResultType = typename std::iterator_traits<FeaturesIterator>::value_type;

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return std::abs(feature_value); });
}

template <signed_features_iterator LeftFeaturesIterator, signed_features_iterator RightFeaturesIterator>
auto manhattan_distance(const LeftFeaturesIterator&  left_features_range_first,
                        const LeftFeaturesIterator&  left_features_range_last,
                        const RightFeaturesIterator& right_features_range_first,
                        const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>()) {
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
template <unsigned_features_iterator FeaturesIterator>
auto unsigned_manhattan_distance_from_origin(const FeaturesIterator& features_range_first,
                                             const FeaturesIterator& features_range_last)
    -> typename std::iterator_traits<FeaturesIterator>::value_type {
    using ResultType = typename std::iterator_traits<FeaturesIterator>::value_type;

    return std::transform_reduce(features_range_first,
                                 features_range_last,
                                 static_cast<ResultType>(0),
                                 std::plus<>(),
                                 [](const auto& feature_value) { return feature_value; });
}

template <unsigned_features_iterator LeftFeaturesIterator, unsigned_features_iterator RightFeaturesIterator>
auto unsigned_manhattan_distance(const LeftFeaturesIterator&  left_features_range_first,
                                 const LeftFeaturesIterator&  left_features_range_last,
                                 const RightFeaturesIterator& right_features_range_first,
                                 const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() -
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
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

template <floating_features_iterator LeftFeaturesIterator, floating_features_iterator RightFeaturesIterator>
auto cosine_similarity(const LeftFeaturesIterator&  left_features_range_first,
                       const LeftFeaturesIterator&  left_features_range_last,
                       const RightFeaturesIterator& right_features_range_first,
                       const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() *
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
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
template <integral_features_iterator LeftFeaturesIterator, integral_features_iterator RightFeaturesIterator>
auto levenshtein_distance(const LeftFeaturesIterator&  left_features_range_first,
                          const LeftFeaturesIterator&  left_features_range_last,
                          const RightFeaturesIterator& right_features_range_first,
                          const RightFeaturesIterator& right_features_range_last)
    -> decltype(std::declval<typename std::iterator_traits<LeftFeaturesIterator>::value_type>() +
                std::declval<typename std::iterator_traits<RightFeaturesIterator>::value_type>()) {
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
// features `auto_distance` is the Manhattan distance and this is its square.
template <features_iterator LeftFeaturesIterator, features_iterator RightFeaturesIterator>
    requires std::same_as<typename std::iterator_traits<LeftFeaturesIterator>::value_type,
                          typename std::iterator_traits<RightFeaturesIterator>::value_type>
auto squared_auto_distance(const LeftFeaturesIterator&  left_features_range_first,
                           const LeftFeaturesIterator&  left_features_range_last,
                           const RightFeaturesIterator& right_features_range_first,
                           const RightFeaturesIterator& right_features_range_last) {
    using FeatureType = typename std::iterator_traits<LeftFeaturesIterator>::value_type;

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
template <feature_value DistanceType>
auto mutual_reachability_distance(const DistanceType& distance,
                                  const DistanceType& left_core_distance,
                                  const DistanceType& right_core_distance) -> DistanceType {
    return std::max(distance, std::max(left_core_distance, right_core_distance));
}

// The same with the number of features fixed at compile time, for the callers that walk a leaf and know
// the feature count once per scan rather than once per candidate. The metric follows the feature type,
// exactly as `squared_auto_distance` does: Euclidean for floating point features, the squared Manhattan
// distance for integral ones.
template <std::size_t NFeatures,
          typename ResultType,
          features_iterator LeftFeaturesIterator,
          features_iterator RightFeaturesIterator>
    requires(NFeatures > 0) && std::same_as<typename std::iterator_traits<LeftFeaturesIterator>::value_type,
                                            typename std::iterator_traits<RightFeaturesIterator>::value_type>
auto squared_auto_distance_n(const LeftFeaturesIterator&  left_features_range_first,
                             const RightFeaturesIterator& right_features_range_first) -> ResultType {
    using FeatureType = typename std::iterator_traits<LeftFeaturesIterator>::value_type;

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
template <feature_value DistanceType>
auto distance_from_squared(const DistanceType& squared_distance) {
    if constexpr (std::is_floating_point_v<DistanceType>) {
        return std::sqrt(squared_distance);

    } else {
        return static_cast<DistanceType>(std::sqrt(static_cast<double>(squared_distance)));
    }
}

template <features_iterator FeaturesIterator>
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

template <features_iterator LeftFeaturesIterator, features_iterator RightFeaturesIterator>
    requires std::same_as<typename std::iterator_traits<LeftFeaturesIterator>::value_type,
                          typename std::iterator_traits<RightFeaturesIterator>::value_type>
auto auto_distance(const LeftFeaturesIterator&  left_features_range_first,
                   const LeftFeaturesIterator&  left_features_range_last,
                   const RightFeaturesIterator& right_features_range_first,
                   const RightFeaturesIterator& right_features_range_last) {
    using FeatureType1 = typename std::iterator_traits<LeftFeaturesIterator>::value_type;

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