#pragma once

#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <span>

namespace ffcl::search::buffer {

// The nearest samples of a query that belong to another component than the query's: the single-tree Boruvka
// step. Candidates are ranked by their Euclidean distance, or by their mutual reachability distance when core
// distances are set.
template <datastruct::bounds::query_bound Bound>
class WithUnionFind : public StaticBuffer<WithUnionFind<Bound>> {
  public:
    using BaseType  = StaticBuffer<WithUnionFind<Bound>>;
    using BoundType = Bound;
    using IndexType = typename BaseType::IndexType;

    using DistanceType = typename BaseType::DistanceType;

    using UnionFindType = datastruct::UnionFind<IndexType>;

    WithUnionFind(BoundType            bound,
                  const UnionFindType& union_find,
                  const IndexType&     query_representative,
                  IndexType            max_capacity = kUnlimitedCapacity)
      : BaseType(bound, max_capacity)
      , union_find_ptr_{&union_find}
      , query_representative_{query_representative} {}

    // a query without a bound
    WithUnionFind(typename BoundType::CentroidType query,
                  const UnionFindType&             union_find,
                  const IndexType&                 query_representative,
                  IndexType                        max_capacity =
                      kUnlimitedCapacity) requires std::constructible_from<BoundType, typename BoundType::CentroidType>
      : WithUnionFind(BoundType(query), union_find, query_representative, max_capacity) {}

    // Rank the candidates by their mutual reachability distance: the largest of their distance to the query and
    // the two core distances.
    void set_core_distances(const DistanceType* core_distances, const IndexType& query_index) {
        core_distances_ptr_ = core_distances;
        query_index_        = query_index;
    }

    // The component of every sample, looked up once per Boruvka step instead of once per candidate.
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
        return representatives_ptr_ ? representatives_ptr_[index_candidate] : union_find_ptr_->find(index_candidate);
    }

    auto distance_floor() const -> DistanceType {
        return core_distances_ptr_ ? core_distances_ptr_[query_index_] : DistanceType{};
    }

    auto mutual_reachability_distance(const IndexType& index_candidate, DistanceType distance_candidate) const
        -> DistanceType {
        if (!core_distances_ptr_) {
            return distance_candidate;
        }
        return common::math::heuristics::mutual_reachability_distance(distance_candidate,
                                                                      core_distances_ptr_[query_index_],
                                                                      core_distances_ptr_[index_candidate]);
    }

    void update_impl(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        // a candidate of the query's own component cannot be an edge of the spanning tree
        if (query_representative_ == candidate_representative(index_candidate)) {
            return;
        }
        const auto candidate_distance = common::math::heuristics::distance_from_squared(squared_distance_candidate);

        this->try_update_static_buffers(index_candidate,
                                        mutual_reachability_distance(index_candidate, candidate_distance));
    }

    template <indices_span Indices, samples_view Samples>
    void partial_search_impl(const Indices& indices, const Samples& samples) {
        this->scan_indices(indices, samples);
    }

  private:
    const UnionFindType* union_find_ptr_;
    IndexType            query_representative_;

    const DistanceType* core_distances_ptr_ = nullptr;
    IndexType           query_index_        = 0;

    const IndexType* representatives_ptr_ = nullptr;
};

template <typename Bound>
struct static_base_traits<WithUnionFind<Bound>>
  : static_base_traits_defaults<Bound, /*RanksBySquaredDistance=*/false, /*HoistsFeatureDispatch=*/false> {};

template <typename T, std::size_t N, typename UnionFind, typename Index>
WithUnionFind(std::span<T, N>, const UnionFind&, Index)
    -> WithUnionFind<datastruct::bounds::UnboundedBall<std::remove_cv_t<T>, N>>;

template <typename T, std::size_t N, typename UnionFind, typename Index>
WithUnionFind(std::span<T, N>, const UnionFind&, Index, Index)
    -> WithUnionFind<datastruct::bounds::UnboundedBall<std::remove_cv_t<T>, N>>;

template <datastruct::bounds::query_bound Bound, typename UnionFind, typename Index>
WithUnionFind(Bound, const UnionFind&, Index) -> WithUnionFind<Bound>;

template <datastruct::bounds::query_bound Bound, typename UnionFind, typename Index>
WithUnionFind(Bound, const UnionFind&, Index, Index) -> WithUnionFind<Bound>;

}  // namespace ffcl::search::buffer
