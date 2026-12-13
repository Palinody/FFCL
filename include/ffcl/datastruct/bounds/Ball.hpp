#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/bounds/StaticBoundWithCentroid.hpp"
#include "ffcl/datastruct/vector/FeaturesVector.hpp"

namespace ffcl::datastruct::bounds {

template <typename Value, std::size_t NFeatures = 0>
class Ball : public StaticBoundWithCentroid<Ball<Value, NFeatures>> {
  public:
    using ValueType = Value;

    using CentroidType = FeaturesVector<ValueType, NFeatures>;

    using IteratorType = typename CentroidType::Iterator;

    Ball(const CentroidType& centroid, const ValueType& radius);
    Ball(CentroidType&& centroid, const ValueType& radius) noexcept;

    constexpr auto diameter_impl() const;

    std::size_t n_features_impl() const;

    template <typename OtherFeaturesIterator>
    constexpr bool is_in_bounds_impl(const OtherFeaturesIterator& features_range_first,
                                     const OtherFeaturesIterator& features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto distance_to_centroid_impl(const OtherFeaturesIterator& features_range_first,
                                             const OtherFeaturesIterator& features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto compute_distance_to_centroid_if_within_bounds_impl(
        const OtherFeaturesIterator& features_range_first,
        const OtherFeaturesIterator& features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto squared_distance_to_centroid_impl(const OtherFeaturesIterator& features_range_first,
                                                     const OtherFeaturesIterator& features_range_last) const;

    template <typename SquaredType>
    constexpr bool is_within_squared_bounds_impl(const SquaredType& squared_distance) const;

    constexpr auto centroid_to_furthest_bound_distance_impl() const;
    constexpr auto centroid_to_bound_distance_impl(std::size_t feature_index) const;

    const auto&    centroid_impl() const;
    constexpr auto centroid_begin_impl() const;
    constexpr auto centroid_end_impl() const;

  private:
    CentroidType centroid_;
    ValueType    radius_;
    // The radius squared in double precision: a float radius and a float squared distance are both
    // exact there, so the squared test agrees with `distance < radius` at the boundary.
    double squared_radius_;
};

template <typename Value, std::size_t NFeatures>
Ball<Value, NFeatures>::Ball(const CentroidType& centroid, const ValueType& radius)
  : centroid_{centroid}
  , radius_{radius}
  , squared_radius_{static_cast<double>(radius) * static_cast<double>(radius)} {}

template <typename Value, std::size_t NFeatures>
Ball<Value, NFeatures>::Ball(CentroidType&& centroid, const ValueType& radius) noexcept
  : centroid_{std::move(centroid)}
  , radius_{radius}
  , squared_radius_{static_cast<double>(radius) * static_cast<double>(radius)} {}

template <typename Value, std::size_t NFeatures>
constexpr auto Ball<Value, NFeatures>::diameter_impl() const {
    return 2 * radius_;
}

template <typename Value, std::size_t NFeatures>
std::size_t Ball<Value, NFeatures>::n_features_impl() const {
    return centroid_.size();
}

template <typename Value, std::size_t NFeatures>
template <typename OtherFeaturesIterator>
constexpr bool Ball<Value, NFeatures>::is_in_bounds_impl(const OtherFeaturesIterator& features_range_first,
                                                         const OtherFeaturesIterator& features_range_last) const {
    assert(centroid_.size() == static_cast<std::size_t>(std::distance(features_range_first, features_range_last)));
    return distance_to_centroid_impl(features_range_first, features_range_last) < radius_;
}

template <typename Value, std::size_t NFeatures>
template <typename OtherFeaturesIterator>
constexpr auto Ball<Value, NFeatures>::distance_to_centroid_impl(
    const OtherFeaturesIterator& features_range_first,
    const OtherFeaturesIterator& features_range_last) const {
    assert(centroid_.size() == static_cast<std::size_t>(std::distance(features_range_first, features_range_last)));
    return common::math::heuristics::auto_distance(features_range_first,
                                                   features_range_last,
                                                   centroid_.begin(),
                                                   centroid_.end());
}

template <typename Value, std::size_t NFeatures>
template <typename OtherFeaturesIterator>
constexpr auto Ball<Value, NFeatures>::compute_distance_to_centroid_if_within_bounds_impl(
    const OtherFeaturesIterator& features_range_first,
    const OtherFeaturesIterator& features_range_last) const {
    assert(centroid_.size() == static_cast<std::size_t>(std::distance(features_range_first, features_range_last)));
    const auto feature_distance = distance_to_centroid_impl(features_range_first, features_range_last);
    return feature_distance < radius_ ? std::optional<ValueType>(feature_distance) : std::nullopt;
}

template <typename Value, std::size_t NFeatures>
template <typename OtherFeaturesIterator>
constexpr auto Ball<Value, NFeatures>::squared_distance_to_centroid_impl(
    const OtherFeaturesIterator& features_range_first,
    const OtherFeaturesIterator& features_range_last) const {
    assert(centroid_.size() == static_cast<std::size_t>(std::distance(features_range_first, features_range_last)));
    return common::math::heuristics::squared_auto_distance(features_range_first,
                                                           features_range_last,
                                                           centroid_.begin(),
                                                           centroid_.end());
}

// The radius is squared in double precision, where a float radius and a float squared distance are
// both exact, so the test agrees with `distance < radius` instead of drifting at the boundary.
template <typename Value, std::size_t NFeatures>
template <typename SquaredType>
constexpr bool Ball<Value, NFeatures>::is_within_squared_bounds_impl(const SquaredType& squared_distance) const {
    return static_cast<double>(squared_distance) < squared_radius_;
}

template <typename Value, std::size_t NFeatures>
constexpr auto Ball<Value, NFeatures>::centroid_to_furthest_bound_distance_impl() const {
    return radius_;
}

template <typename Value, std::size_t NFeatures>
constexpr auto Ball<Value, NFeatures>::centroid_to_bound_distance_impl(std::size_t feature_index) const {
    common::ignore_parameters(feature_index);
    return radius_;
}

template <typename Value, std::size_t NFeatures>
const auto& Ball<Value, NFeatures>::centroid_impl() const {
    return centroid_;
}

template <typename Value, std::size_t NFeatures>
constexpr auto Ball<Value, NFeatures>::centroid_begin_impl() const {
    return centroid_.begin();
}

template <typename Value, std::size_t NFeatures>
constexpr auto Ball<Value, NFeatures>::centroid_end_impl() const {
    return centroid_.end();
}

template <typename FeaturesIterator>
class BallView : public StaticBoundWithCentroid<BallView<FeaturesIterator>> {
  public:
    static_assert(common::is_iterator<FeaturesIterator>::value, "FeaturesIterator is not an iterator");

    using ValueType = typename std::iterator_traits<FeaturesIterator>::value_type;

    static_assert(std::is_trivial_v<ValueType>, "ValueType must be trivial.");

    using IteratorType = FeaturesIterator;

    BallView(const FeaturesIterator& center_point_range_first,
             const FeaturesIterator& center_point_range_last,
             const ValueType&        radius);

    constexpr auto diameter_impl() const;

    std::size_t n_features_impl() const;

    template <typename OtherFeaturesIterator>
    constexpr bool is_in_bounds_impl(const OtherFeaturesIterator& other_features_range_first,
                                     const OtherFeaturesIterator& other_features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto distance_to_centroid_impl(const OtherFeaturesIterator& other_features_range_first,
                                             const OtherFeaturesIterator& other_features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto compute_distance_to_centroid_if_within_bounds_impl(
        const OtherFeaturesIterator& other_features_range_first,
        const OtherFeaturesIterator& other_features_range_last) const;

    template <typename OtherFeaturesIterator>
    constexpr auto squared_distance_to_centroid_impl(const OtherFeaturesIterator& other_features_range_first,
                                                     const OtherFeaturesIterator& other_features_range_last) const;

    template <typename SquaredType>
    constexpr bool is_within_squared_bounds_impl(const SquaredType& squared_distance) const;

    constexpr auto centroid_to_furthest_bound_distance_impl() const;
    constexpr auto centroid_to_bound_distance_impl(std::size_t feature_index) const;

    auto           centroid_impl() const;
    constexpr auto centroid_begin_impl() const;
    constexpr auto centroid_end_impl() const;

  private:
    FeaturesIterator centroid_features_range_first_, centroid_features_range_last_;
    ValueType        radius_;
    double           squared_radius_;
};

template <typename FeaturesIterator>
BallView<FeaturesIterator>::BallView(const FeaturesIterator& center_point_range_first,
                                     const FeaturesIterator& center_point_range_last,
                                     const ValueType&        radius)
  : centroid_features_range_first_{center_point_range_first}
  , centroid_features_range_last_{center_point_range_last}
  , radius_{radius}
  , squared_radius_{static_cast<double>(radius) * static_cast<double>(radius)} {}

template <typename FeaturesIterator>
constexpr auto BallView<FeaturesIterator>::diameter_impl() const {
    return 2 * radius_;
}

template <typename FeaturesIterator>
std::size_t BallView<FeaturesIterator>::n_features_impl() const {
    return std::distance(centroid_features_range_first_, centroid_features_range_last_);
}

template <typename FeaturesIterator>
template <typename OtherFeaturesIterator>
constexpr bool BallView<FeaturesIterator>::is_in_bounds_impl(
    const OtherFeaturesIterator& other_features_range_first,
    const OtherFeaturesIterator& other_features_range_last) const {
    assert(n_features_impl() ==
           static_cast<std::size_t>(std::distance(other_features_range_first, other_features_range_last)));
    return distance_to_centroid_impl(other_features_range_first, other_features_range_last) < radius_;
}

template <typename FeaturesIterator>
template <typename OtherFeaturesIterator>
constexpr auto BallView<FeaturesIterator>::distance_to_centroid_impl(
    const OtherFeaturesIterator& other_features_range_first,
    const OtherFeaturesIterator& other_features_range_last) const {
    assert(n_features_impl() ==
           static_cast<std::size_t>(std::distance(other_features_range_first, other_features_range_last)));
    return common::math::heuristics::auto_distance(other_features_range_first,
                                                   other_features_range_last,
                                                   centroid_features_range_first_,
                                                   centroid_features_range_last_);
}

template <typename FeaturesIterator>
template <typename OtherFeaturesIterator>
constexpr auto BallView<FeaturesIterator>::compute_distance_to_centroid_if_within_bounds_impl(
    const OtherFeaturesIterator& other_features_range_first,
    const OtherFeaturesIterator& other_features_range_last) const {
    assert(n_features_impl() ==
           static_cast<std::size_t>(std::distance(other_features_range_first, other_features_range_last)));
    const auto feature_distance = distance_to_centroid_impl(other_features_range_first, other_features_range_last);
    return feature_distance < radius_ ? std::optional<ValueType>(feature_distance) : std::nullopt;
}

template <typename FeaturesIterator>
template <typename OtherFeaturesIterator>
constexpr auto BallView<FeaturesIterator>::squared_distance_to_centroid_impl(
    const OtherFeaturesIterator& other_features_range_first,
    const OtherFeaturesIterator& other_features_range_last) const {
    assert(n_features_impl() ==
           static_cast<std::size_t>(std::distance(other_features_range_first, other_features_range_last)));
    return common::math::heuristics::squared_auto_distance(other_features_range_first,
                                                           other_features_range_last,
                                                           centroid_features_range_first_,
                                                           centroid_features_range_last_);
}

template <typename FeaturesIterator>
template <typename SquaredType>
constexpr bool BallView<FeaturesIterator>::is_within_squared_bounds_impl(const SquaredType& squared_distance) const {
    return static_cast<double>(squared_distance) < squared_radius_;
}

template <typename FeaturesIterator>
constexpr auto BallView<FeaturesIterator>::centroid_to_furthest_bound_distance_impl() const {
    return radius_;
}

template <typename FeaturesIterator>
constexpr auto BallView<FeaturesIterator>::centroid_to_bound_distance_impl(std::size_t feature_index) const {
    common::ignore_parameters(feature_index);
    return radius_;
}

template <typename FeaturesIterator>
auto BallView<FeaturesIterator>::centroid_impl() const {
    return std::vector(centroid_features_range_first_, centroid_features_range_last_);
}

template <typename FeaturesIterator>
constexpr auto BallView<FeaturesIterator>::centroid_begin_impl() const {
    return centroid_features_range_first_;
}

template <typename FeaturesIterator>
constexpr auto BallView<FeaturesIterator>::centroid_end_impl() const {
    return centroid_features_range_last_;
}

// A ball restricts which samples belong to the query: everything inside the radius, and nothing else.
template <typename Value, std::size_t NFeatures>
struct is_distance_bounded<Ball<Value, NFeatures>> : std::true_type {};

template <typename FeaturesIterator>
struct is_distance_bounded<BallView<FeaturesIterator>> : std::true_type {};

}  // namespace ffcl::datastruct::bounds