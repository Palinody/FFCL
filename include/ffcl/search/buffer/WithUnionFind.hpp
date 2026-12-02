#pragma once

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/UnionFind.hpp"

#include <algorithm>
#include <optional>
#include <vector>

namespace ffcl::search::buffer {

template <typename DistancesIterator, typename Bound = datastruct::bounds::UnboundedBallView<DistancesIterator>>
class WithUnionFind : public StaticBuffer<WithUnionFind<DistancesIterator, Bound>> {
  public:
    using BoundType = Bound;

    using IndexType    = std::size_t;
    using DistanceType = typename std::iterator_traits<DistancesIterator>::value_type;

    using IndicesType   = datastruct::SmallVector<IndexType, kInlineBufferCapacity>;
    using DistancesType = datastruct::SmallVector<DistanceType, kInlineBufferCapacity>;

    using IndicesIteratorType   = typename IndicesType::iterator;
    using DistancesIteratorType = DistancesIterator;

    using UnionFindConstReference = const datastruct::UnionFind<IndexType>&;

    WithUnionFind(BoundType&&             bound,
                  UnionFindConstReference union_find_const_ref,
                  const IndexType&        query_representative,
                  const IndexType&        max_capacity = common::infinity<IndexType>())
      : StaticBuffer<WithUnionFind<DistancesIterator, BoundType>>(std::forward<BoundType>(bound), max_capacity)
      , union_find_const_ref_{union_find_const_ref}
      , query_representative_{query_representative} {}

    WithUnionFind(const DistancesIterator& centroid_features_query_first,
                  const DistancesIterator& centroid_features_query_last,
                  UnionFindConstReference  union_find_const_ref,
                  const IndexType&         query_representative,
                  const IndexType&         max_capacity = common::infinity<IndexType>())
      : WithUnionFind(BoundType(centroid_features_query_first, centroid_features_query_last),
                      union_find_const_ref,
                      query_representative,
                      max_capacity) {}

    // Optional mutual reachability support: when core distances are provided, the buffered distance is the
    // mutual reachability distance `max(d(query, candidate), core(query), core(candidate))` instead of the raw
    // distance. This is what HDBSCAN* needs; plain Boruvka leaves it unset and keeps the raw distance.
    void set_core_distances(const DistanceType* core_distances, const IndexType& query_index) {
        core_distances_ptr_ = core_distances;
        query_index_        = query_index;
    }

    // Optional precomputed representative per sample. The union-find does not change during a Boruvka step,
    // so the path-compression walk of `find()` does not have to be repeated for every candidate.
    void set_representatives(const IndexType* representatives) {
        representatives_ptr_ = representatives;
    }

    // Start the buffer with a candidate the caller already knows, in the buffer's own ranking space. The
    // single-tree Boruvka step seeds every query with its component's current lightest edge, so that the
    // traversal prunes against it from the first node instead of rediscovering it.
    void seed(const IndexType& index_candidate, const DistanceType& ranking_candidate) {
        this->try_update_static_buffers(index_candidate, ranking_candidate);
    }

    auto candidate_representative(const IndexType& index_candidate) const -> IndexType {
        return representatives_ptr_ ? representatives_ptr_[static_cast<std::size_t>(index_candidate)]
                                    : union_find_const_ref_.find(index_candidate);
    }

    // Every candidate's mutual reachability distance is at least the query's own core distance, so a
    // full buffer holding a candidate at that distance cannot be improved.
    auto distance_floor() const -> DistanceType {
        return core_distances_ptr_ ? core_distances_ptr_[query_index_] : DistanceType{};
    }

    auto mutual_reachability_distance(const IndexType& index_candidate, DistanceType distance_candidate) const
        -> DistanceType {
        if (!core_distances_ptr_) {
            return distance_candidate;
        }
        return common::math::heuristics::mutual_reachability_distance(
            distance_candidate,
            core_distances_ptr_[query_index_],
            core_distances_ptr_[static_cast<std::size_t>(index_candidate)]);
    }

    // `squared_distance_candidate` is what the bound reported: the squared distance to the query.
    void update_impl(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        const auto candidate_representative = this->candidate_representative(index_candidate);

        // consider an update only if the candidate is not in the same component as the representative of the component
        const bool not_in_same_component = query_representative_ != candidate_representative;

        if (!not_in_same_component) {
            return;
        }
        // This buffer ranks by the mutual reachability distance, which is Euclidean, so the candidate
        // distance is needed before the admission test can run.
        const auto candidate_distance = common::math::heuristics::distance_from_squared(squared_distance_candidate);

        if (!core_distances_ptr_) {
            this->try_update_static_buffers(index_candidate, candidate_distance);
            return;
        }
        this->try_update_static_buffers(index_candidate,
                                        mutual_reachability_distance(index_candidate, candidate_distance));
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator>
    void partial_search_impl(const OtherIndicesIterator& indices_range_first,
                             const OtherIndicesIterator& indices_range_last,
                             const OtherSamplesIterator& samples_range_first,
                             const OtherSamplesIterator& samples_range_last,
                             std::size_t                 n_features) {
        ffcl::common::ignore_parameters(samples_range_last);

        this->scan_indices(indices_range_first, indices_range_last, samples_range_first, n_features);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator, typename OptionalType>
    void partial_search_impl(const OtherIndicesIterator&  indices_range_first,
                             const OtherIndicesIterator&  indices_range_last,
                             const OtherSamplesIterator&  samples_range_first,
                             const OtherSamplesIterator&  samples_range_last,
                             std::size_t                  n_features,
                             std::optional<OptionalType>& candidates_component_membership) {
        ffcl::common::ignore_parameters(samples_range_last);

        this->scan_indices(indices_range_first,
                           indices_range_last,
                           samples_range_first,
                           n_features,
                           candidates_component_membership);
    }

  private:
    UnionFindConstReference union_find_const_ref_;
    IndexType               query_representative_;
    // Optional core distances (indexed by sample) used to compute mutual reachability distances.
    const DistanceType* core_distances_ptr_ = nullptr;
    IndexType           query_index_        = 0;
    // Optional precomputed union-find representatives (see `set_representatives`).
    const IndexType* representatives_ptr_ = nullptr;
};

// Declare and define a static_base_traits specialization for WithUnionFind:
template <typename DistancesIterator, typename Bound>
struct static_base_traits<WithUnionFind<DistancesIterator, Bound>>
  : static_base_traits_defaults<WithUnionFind<DistancesIterator, Bound>,
                                Bound,
                                DistancesIterator,
                                /*RanksBySquaredDistance=*/false,
                                /*HoistsFeatureDispatch=*/false> {};

template <typename Bound, typename UnionFindConstReference, typename Index>
WithUnionFind(Bound&&, UnionFindConstReference, const Index&) -> WithUnionFind<typename Bound::IteratorType, Bound>;

template <typename DistancesIterator, typename UnionFindConstReference, typename Index>
WithUnionFind(const DistancesIterator&, const DistancesIterator&, UnionFindConstReference, const Index&)
    -> WithUnionFind<DistancesIterator, datastruct::bounds::UnboundedBallView<DistancesIterator>>;

// ---

template <typename Bound, typename UnionFindConstReference, typename Index>
WithUnionFind(Bound&&, UnionFindConstReference, const Index&, const Index&)
    -> WithUnionFind<typename Bound::IteratorType, Bound>;

template <typename DistancesIterator, typename UnionFindConstReference, typename Index>
WithUnionFind(const DistancesIterator&, const DistancesIterator&, UnionFindConstReference, const Index&, const Index&)
    -> WithUnionFind<DistancesIterator, datastruct::bounds::UnboundedBallView<DistancesIterator>>;

}  // namespace ffcl::search::buffer