#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include "ffcl/datastruct/bounds/StaticBoundWithCentroid.hpp"

#include "ffcl/datastruct/bounds/UnboundedBall.hpp"  // default bound

#include "ffcl/datastruct/vector/SmallVector.hpp"

#include <cstddef>
#include <optional>
#include <tuple>
#include <vector>

namespace ffcl::search::buffer {

// Number of results a buffer holds inside itself before it spills to the heap. A k-nearest-neighbours
// query with k up to this value therefore never allocates.
inline constexpr std::size_t kInlineBufferCapacity = 16;

// https://stackoverflow.com/questions/6006614/c-static-polymorphism-crtp-and-using-typedefs-from-derived-classes
template <typename DerivedBuffer>
struct static_base_traits;

template <class DerivedBuffer>
class StaticBuffer {
  public:
    using BoundType = typename static_base_traits<DerivedBuffer>::BoundType;

    static_assert(common::is_crtp_of<BoundType, datastruct::bounds::StaticBoundWithCentroid>::value,
                  "BoundType does not inherit from datastruct::bounds::StaticBoundWithCentroid<Derived>");

    using IndexType    = typename static_base_traits<DerivedBuffer>::IndexType;
    using DistanceType = typename static_base_traits<DerivedBuffer>::DistanceType;

    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(std::is_trivial_v<DistanceType>, "DistanceType must be trivial.");

    using IndicesType   = typename static_base_traits<DerivedBuffer>::IndicesType;
    using DistancesType = typename static_base_traits<DerivedBuffer>::DistancesType;

    using IndicesIteratorType   = typename static_base_traits<DerivedBuffer>::IndicesIteratorType;
    using DistancesIteratorType = typename static_base_traits<DerivedBuffer>::DistancesIteratorType;

    static_assert(common::is_iterator<IndicesIteratorType>::value, "IndicesIteratorType is not an iterator");
    static_assert(common::is_iterator<DistancesIteratorType>::value, "DistancesIteratorType is not an iterator");

    explicit StaticBuffer(BoundType&& bound, const IndexType& max_capacity = common::infinity<IndexType>())
      : bound_{std::forward<BoundType>(bound)}
      , indices_{}
      , distances_{}
      , closest_index_{0}
      , closest_distance_{common::infinity<DistanceType>()}
      , buffer_index_of_furthest_index_{0}
      , furthest_distance_{common::infinity<DistanceType>()}
      , furthest_ranking_{common::infinity<DistanceType>()}
      , max_capacity_{max_capacity} {
        // A capacity-bounded buffer (kNN) knows its final size up front, so reserve it once instead of
        // letting the two vectors grow geometrically: a k = 2 query used to allocate four times, a k = 10
        // query ten times. An unbounded buffer (radius search) has no size to reserve for - its sentinel
        // capacity is 0, see `common::infinity` for integer types.
        if (max_capacity_ != 0) {
            indices_.reserve(max_capacity_);
            distances_.reserve(max_capacity_);
            ranking_distances_.reserve(max_capacity_);

        } else {
            // An unbounded buffer (radius search) has no final size, but most neighbourhoods are small, so
            // a modest reservation removes the first growth steps without wasting anything on the rare
            // dense one.
            indices_.reserve(kDefaultUnboundedReserve);
            distances_.reserve(kDefaultUnboundedReserve);
            ranking_distances_.reserve(kDefaultUnboundedReserve);
        }
    }

    constexpr auto centroid_begin() const {
        return bound_.centroid_begin();
    }

    const BoundType& bound() const {
        return bound_;
    }

    constexpr auto centroid_end() const {
        return bound_.centroid_end();
    }

    auto indices() const {
        return indices_;
    }

    auto distances() const {
        return distances_;
    }

    const auto& indices_const_ref() const& {
        return indices_;
    }

    const auto& distances_const_ref() const& {
        return distances_;
    }

    auto&& move_indices() && {
        return std::move(indices_);
    }

    auto&& move_distances() && {
        return std::move(distances_);
    }

    std::size_t size() const {
        return indices_.size();
    }

    std::size_t max_capacity() const {
        return max_capacity_;
    }

    std::size_t remaining_capacity() const {
        return max_capacity() - size();
    }

    bool empty() const {
        return indices_.empty();
    }

    IndexType closest_index() const {
        return closest_index_;
    }

    DistanceType closest_distance() const {
        return closest_distance_;
    }

    IndexType furthest_index() const {
        return indices_[buffer_index_of_furthest_index_];
    }

    DistanceType furthest_distance() const {
        return furthest_distance_;
    }

    DistanceType furthest_distance(const IndexType& feature_index) const {
        common::ignore_parameters(feature_index);
        return furthest_distance();
    }

    // A lower bound on the distance of any candidate the buffer could still accept. A full buffer whose
    // furthest candidate already sits at the floor cannot be improved, so the traversal stops there.
    // Zero for a plain k-nearest-neighbours buffer, the query's own core distance for the union-find
    // buffer: mutual reachability is never below it.
    DistanceType distance_floor() const {
        return DistanceType{};
    }

    // `squared_distance_candidate` is the squared distance the bound reported for the candidate.
    void update(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        static_base_traits<DerivedBuffer>::call_update(static_cast<DerivedBuffer*>(this),
                                                       index_candidate,
                                                       squared_distance_candidate);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator>
    void partial_search(const OtherIndicesIterator& indices_range_first,
                        const OtherIndicesIterator& indices_range_last,
                        const OtherSamplesIterator& samples_range_first,
                        const OtherSamplesIterator& samples_range_last,
                        std::size_t                 n_features) {
        static_base_traits<DerivedBuffer>::call_partial_search(static_cast<DerivedBuffer*>(this),
                                                               indices_range_first,
                                                               indices_range_last,
                                                               samples_range_first,
                                                               samples_range_last,
                                                               n_features);
    }

    template <typename OptionalType>
    void update(const IndexType&             index_candidate,
                const DistanceType&          squared_distance_candidate,
                std::optional<OptionalType>& optional_parameter) {
        static_base_traits<DerivedBuffer>::call_update(static_cast<DerivedBuffer*>(this),
                                                       index_candidate,
                                                       squared_distance_candidate,
                                                       optional_parameter);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator, typename OptionalType>
    void partial_search(const OtherIndicesIterator&  indices_range_first,
                        const OtherIndicesIterator&  indices_range_last,
                        const OtherSamplesIterator&  samples_range_first,
                        const OtherSamplesIterator&  samples_range_last,
                        std::size_t                  n_features,
                        std::optional<OptionalType>& optional_parameter) {
        static_base_traits<DerivedBuffer>::call_partial_search(static_cast<DerivedBuffer*>(this),
                                                               indices_range_first,
                                                               indices_range_last,
                                                               samples_range_first,
                                                               samples_range_last,
                                                               n_features,
                                                               optional_parameter);
    }

  protected:
    // Admission and insertion of one candidate, ranked by its squared distance. The square root is only
    // taken for a candidate that is actually kept, so a rejected candidate costs no square root.
    void try_update_static_buffers(const IndexType& index_candidate, const DistanceType& squared_candidate) {
        // reject on the squared distance before the square root
        if (size() && !remaining_capacity() && !(squared_candidate < furthest_ranking_)) {
            return;
        }
        insert_candidate(index_candidate,
                         squared_candidate,
                         common::math::heuristics::distance_from_squared(squared_candidate));
    }

    // Same, for a buffer whose ranking value is not the plain squared distance: the union-find buffer
    // ranks by the mutual reachability distance, which is already Euclidean. The caller supplies the
    // distance it reports, so that no re-squaring can round it.
    void try_update_static_buffers(const IndexType&    index_candidate,
                                   const DistanceType& ranking_candidate,
                                   const DistanceType& distance_candidate) {
        if (size() && !remaining_capacity() && !(ranking_candidate < furthest_ranking_)) {
            return;
        }
        insert_candidate(index_candidate, ranking_candidate, distance_candidate);
    }

  private:
    void insert_candidate(const IndexType&    index_candidate,
                          const DistanceType& ranking_candidate,
                          const DistanceType& distance_candidate) {
        // update by default if it's being updated for the first time
        if (!size()) {
            closest_index_    = index_candidate;
            closest_distance_ = distance_candidate;
            // buffer_index_of_furthest_index_ stays 0 (default initialized)
            furthest_distance_ = distance_candidate;
            furthest_ranking_  = ranking_candidate;

            indices_.emplace_back(index_candidate);
            distances_.emplace_back(distance_candidate);
            ranking_distances_.emplace_back(ranking_candidate);
        }
        // always populate if the max capacity isnt reached
        else if (remaining_capacity()) {
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            // if the candidate's distance is greater than the current bound distance, we loosen the bound
            if (ranking_candidate > furthest_ranking_) {
                buffer_index_of_furthest_index_ = indices_.size();
                furthest_distance_              = distance_candidate;
                furthest_ranking_               = ranking_candidate;
            }
            indices_.emplace_back(index_candidate);
            distances_.emplace_back(distance_candidate);
            ranking_distances_.emplace_back(ranking_candidate);
        }
        // populate if the max capacity is reached and the candidate ranks before the furthest one
        else if (ranking_candidate < furthest_ranking_) {
            // Fast path for the single-candidate buffers (the common Boruvka case): the closest and the
            // furthest candidate are the same element, so no rescan of the buffer is needed.
            if (max_capacity_ == 1) {
                closest_index_                  = index_candidate;
                closest_distance_               = distance_candidate;
                furthest_distance_              = distance_candidate;
                furthest_ranking_               = ranking_candidate;
                buffer_index_of_furthest_index_ = 0;
                indices_[0]                     = index_candidate;
                distances_[0]                   = distance_candidate;
                ranking_distances_[0]           = ranking_candidate;
                return;
            }
            // If distance_candidate is lesser than furthest_distance, it could as well be lesser than the closest one.
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            // replace the previous greatest distance now that the vectors overflow the max capacity
            indices_[buffer_index_of_furthest_index_]           = index_candidate;
            distances_[buffer_index_of_furthest_index_]         = distance_candidate;
            ranking_distances_[buffer_index_of_furthest_index_] = ranking_candidate;
            // find the new furthest neighbor and update the cache accordingly
            std::tie(buffer_index_of_furthest_index_, furthest_ranking_) =
                common::math::statistics::get_max_index_value_pair(ranking_distances_.begin(),
                                                                   ranking_distances_.end());
            furthest_distance_ = distances_[buffer_index_of_furthest_index_];
        }
    }

  protected:
    static constexpr std::size_t kDefaultUnboundedReserve = 64;

    BoundType bound_;

    IndicesType   indices_;
    DistancesType distances_;
    // The value the candidates are ranked by, parallel to `distances_`. For the plain buffers it is the
    // squared distance; the union-find buffer ranks by the mutual reachability distance instead.
    DistancesType ranking_distances_;

    IndexType    closest_index_;
    DistanceType closest_distance_;

    IndexType    buffer_index_of_furthest_index_;
    DistanceType furthest_distance_;
    DistanceType furthest_ranking_;

    IndexType max_capacity_;
};

struct StaticBufferLessComparator {
    template <typename Buffer1, typename Buffer2>
    bool operator()(const Buffer1& buffer1, const Buffer2& buffer2) const {
        static_assert(common::is_crtp_of<Buffer1, StaticBuffer>::value,
                      "Provided a Buffer that does not inherit from ffcl::search::buffer::StaticBuffer<Derived>");

        static_assert(common::is_crtp_of<Buffer2, StaticBuffer>::value,
                      "Provided a Buffer that does not inherit from ffcl::search::buffer::StaticBuffer<Derived>");

        // Ensures that buffers are sorted by decreasing sizes. If 2 buffers have the same size,
        // sort by increasing furthest_distance.
        return std::tie(buffer2.size(), buffer1.furthest_distance()) <
               std::tie(buffer1.size(), buffer2.furthest_distance());
    }
};

}  // namespace ffcl::search::buffer
