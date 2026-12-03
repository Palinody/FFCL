#pragma once

// The query bounds of the search buffers: a ball around the query point, or no bound at all.
//
// Both hold the query's features as a non-owning `std::span<const T, NFeatures>`, typically a row of the
// caller's samples view, so a compile-time feature count reaches every distance a buffer computes. They
// replace the former CRTP hierarchy (`StaticBoundWithCentroid`, `Ball`/`BallView`,
// `UnboundedBall`/`UnboundedBallView`): the interface is the `query_bound` concept below, and the owning
// variants, which no algorithm used, are gone.

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>

namespace ffcl::datastruct::bounds {

// The largest distance a bound can report: infinity for floating point values, the largest value for
// integral ones (`std::numeric_limits<int>::infinity()` is 0, which would mean "nothing is reachable").
template <feature_value T>
constexpr auto unreachable_distance() -> T {
    if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::infinity();
    } else {
        return std::numeric_limits<T>::max();
    }
}

// What a search buffer needs from its bound.
//  - `centroid()`: the query's features.
//  - `distance_to_centroid(features)` / `squared_distance_to_centroid(features)`: the metric that follows
//    the feature type (Euclidean for floating point, Manhattan for integral).
//  - `is_within_squared_bounds(squared_distance)`: whether a candidate at that squared distance is inside.
//  - `centroid_to_furthest_bound_distance()`: the radius.
//  - `kIsDistanceBounded`: whether the radius can prune the traversal.
template <typename B>
concept query_bound = requires(const B& bound, const typename B::ValueType& value) {
    typename B::ValueType;
    typename B::CentroidType;
    { B::kNFeatures } -> std::convertible_to<std::size_t>;
    { B::kIsDistanceBounded } -> std::convertible_to<bool>;
    { bound.centroid() } -> std::same_as<typename B::CentroidType>;
    { bound.n_features() } -> std::same_as<std::size_t>;
    { bound.distance_to_centroid(bound.centroid()) };
    { bound.squared_distance_to_centroid(bound.centroid()) };
    { bound.is_within_squared_bounds(value) } -> std::same_as<bool>;
    { bound.centroid_to_furthest_bound_distance() } -> std::same_as<typename B::ValueType>;
};

// A ball of radius `radius` around the query.
template <feature_value Value, std::size_t NFeatures = dynamic_extent>
class Ball {
  public:
    using ValueType    = std::remove_cv_t<Value>;
    using CentroidType = std::span<const ValueType, NFeatures>;

    static constexpr std::size_t kNFeatures         = NFeatures;
    static constexpr bool        kIsDistanceBounded = true;

    constexpr Ball(CentroidType centroid, const ValueType& radius)
      : centroid_{centroid}
      , radius_{radius}
      , squared_radius_{static_cast<double>(radius) * static_cast<double>(radius)} {}

    constexpr auto centroid() const -> CentroidType {
        return centroid_;
    }

    constexpr auto n_features() const -> std::size_t {
        return centroid_.size();
    }

    constexpr auto diameter() const -> ValueType {
        return 2 * radius_;
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto distance_to_centroid(const Features& features) const {
        return common::math::heuristics::auto_distance(features, centroid_);
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto squared_distance_to_centroid(const Features& features) const {
        return common::math::heuristics::squared_auto_distance(features, centroid_);
    }

    template <common::math::heuristics::features_range Features>
    constexpr bool is_in_bounds(const Features& features) const {
        return distance_to_centroid(features) < radius_;
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto compute_distance_to_centroid_if_within_bounds(const Features& features) const
        -> std::optional<ValueType> {
        const auto distance = distance_to_centroid(features);
        return distance < radius_ ? std::optional<ValueType>(distance) : std::nullopt;
    }

    // The squared radius is kept in double, so an integral radius cannot overflow when squared.
    template <typename SquaredType>
    constexpr bool is_within_squared_bounds(const SquaredType& squared_distance) const {
        return static_cast<double>(squared_distance) < squared_radius_;
    }

    constexpr auto centroid_to_furthest_bound_distance() const -> ValueType {
        return radius_;
    }

  private:
    CentroidType centroid_;
    ValueType    radius_;
    double       squared_radius_;
};

// No bound: every candidate is inside. The plain k-nearest-neighbours query.
template <feature_value Value, std::size_t NFeatures = dynamic_extent>
class UnboundedBall {
  public:
    using ValueType    = std::remove_cv_t<Value>;
    using CentroidType = std::span<const ValueType, NFeatures>;

    static constexpr std::size_t kNFeatures         = NFeatures;
    static constexpr bool        kIsDistanceBounded = false;

    constexpr explicit UnboundedBall(CentroidType centroid)
      : centroid_{centroid} {}

    constexpr auto centroid() const -> CentroidType {
        return centroid_;
    }

    constexpr auto n_features() const -> std::size_t {
        return centroid_.size();
    }

    constexpr auto diameter() const -> ValueType {
        return unreachable_distance<ValueType>();
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto distance_to_centroid(const Features& features) const {
        return common::math::heuristics::auto_distance(features, centroid_);
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto squared_distance_to_centroid(const Features& features) const {
        return common::math::heuristics::squared_auto_distance(features, centroid_);
    }

    template <common::math::heuristics::features_range Features>
    constexpr bool is_in_bounds(const Features&) const {
        return true;
    }

    template <common::math::heuristics::features_range Features>
    constexpr auto compute_distance_to_centroid_if_within_bounds(const Features& features) const
        -> std::optional<ValueType> {
        return std::optional<ValueType>(distance_to_centroid(features));
    }

    template <typename SquaredType>
    constexpr bool is_within_squared_bounds(const SquaredType&) const {
        return true;
    }

    constexpr auto centroid_to_furthest_bound_distance() const -> ValueType {
        return unreachable_distance<ValueType>();
    }

  private:
    CentroidType centroid_;
};

// Deduction from a query row: `Ball(row(samples, i), radius)`, `UnboundedBall(row(samples, i))`.
template <typename T, std::size_t N, typename Radius>
Ball(std::span<T, N>, Radius) -> Ball<std::remove_cv_t<T>, N>;

template <typename T, std::size_t N>
UnboundedBall(std::span<T, N>) -> UnboundedBall<std::remove_cv_t<T>, N>;

static_assert(query_bound<Ball<float>> && query_bound<Ball<double, 3>>);
static_assert(query_bound<UnboundedBall<float>> && query_bound<UnboundedBall<int, 2>>);

}  // namespace ffcl::datastruct::bounds
