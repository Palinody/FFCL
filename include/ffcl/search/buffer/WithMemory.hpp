#pragma once

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include "ffcl/datastruct/bounds/StaticBoundWithCentroid.hpp"

#include "ffcl/datastruct/bounds/UnboundedBall.hpp"  // default bound

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Utils.hpp"

#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ffcl::search::buffer {

template <typename DistancesIterator,
          typename Bound          = datastruct::bounds::UnboundedBallView<DistancesIterator>,
          typename VisitedIndices = std::unordered_set<std::size_t>>
class WithMemory : public StaticBuffer<WithMemory<DistancesIterator, Bound, VisitedIndices>> {
  public:
    using BoundType = Bound;

    using IndexType    = std::size_t;
    using DistanceType = typename std::iterator_traits<DistancesIterator>::value_type;

    using IndicesType   = datastruct::SmallVector<IndexType, kInlineBufferCapacity>;
    using DistancesType = datastruct::SmallVector<DistanceType, kInlineBufferCapacity>;

    using IndicesIteratorType   = typename IndicesType::iterator;
    using DistancesIteratorType = DistancesIterator;

    using VisitedIndicesIteratorType = typename VisitedIndices::iterator;

  private:
    template <typename T>
    using enable_if_not_integral_t = std::enable_if_t<!std::is_integral_v<T>, bool>;

  public:
    // The constructors spell the visited set `type_identity_t<VisitedIndices>`, so that their implicit deduction
    // guides never deduce `VisitedIndices` from a capacity: only the guides below deduce the visited set's type.
    explicit WithMemory(BoundType&& bound, const IndexType& max_capacity = common::infinity<IndexType>())
      : StaticBuffer<WithMemory<DistancesIteratorType, BoundType, VisitedIndices>>(std::forward<BoundType>(bound),
                                                                                   max_capacity)
      , visited_indices_{}
      , visited_indices_ptr_{&visited_indices_} {}

    WithMemory(BoundType&&                            bound,
               const type_identity_t<VisitedIndices>& visited_indices_reference,
               const IndexType&                       max_capacity = common::infinity<IndexType>())
      : StaticBuffer<WithMemory<DistancesIteratorType, BoundType, VisitedIndices>>(std::forward<BoundType>(bound),
                                                                                   max_capacity)
      , visited_indices_{}
      , visited_indices_ptr_{&visited_indices_reference} {}

    WithMemory(BoundType&&                       bound,
               type_identity_t<VisitedIndices>&& visited_indices,
               const IndexType&                  max_capacity = common::infinity<IndexType>())
      : StaticBuffer<WithMemory<DistancesIteratorType, BoundType, VisitedIndices>>(std::forward<BoundType>(bound),
                                                                                   max_capacity)
      , visited_indices_{std::move(visited_indices)}
      , visited_indices_ptr_{&visited_indices_} {}

    // Any iterator over indices: the visited set is built from the range and owned by the buffer.
    template <typename VisitedIndicesIterator, enable_if_not_integral_t<VisitedIndicesIterator> = true>
    WithMemory(BoundType&&                   bound,
               const VisitedIndicesIterator& visited_indices_first,
               const VisitedIndicesIterator& visited_indices_last,
               const IndexType&              max_capacity = common::infinity<IndexType>())
      : WithMemory(std::move(bound), VisitedIndices(visited_indices_first, visited_indices_last), max_capacity) {}

    WithMemory(const DistancesIteratorType& centroid_features_query_first,
               const DistancesIteratorType& centroid_features_query_last,
               const IndexType&             max_capacity = common::infinity<IndexType>())
      : WithMemory(BoundType{centroid_features_query_first, centroid_features_query_last}, max_capacity) {}

    WithMemory(const DistancesIteratorType&           centroid_features_query_first,
               const DistancesIteratorType&           centroid_features_query_last,
               const type_identity_t<VisitedIndices>& visited_indices_reference,
               const IndexType&                       max_capacity = common::infinity<IndexType>())
      : WithMemory(BoundType{centroid_features_query_first, centroid_features_query_last},
                   visited_indices_reference,
                   max_capacity) {}

    WithMemory(const DistancesIteratorType&      centroid_features_query_first,
               const DistancesIteratorType&      centroid_features_query_last,
               type_identity_t<VisitedIndices>&& visited_indices,
               const IndexType&                  max_capacity = common::infinity<IndexType>())
      : WithMemory(BoundType{centroid_features_query_first, centroid_features_query_last},
                   std::move(visited_indices),
                   max_capacity) {}

    template <typename VisitedIndicesIterator, enable_if_not_integral_t<VisitedIndicesIterator> = true>
    WithMemory(const DistancesIteratorType&  centroid_features_query_first,
               const DistancesIteratorType&  centroid_features_query_last,
               const VisitedIndicesIterator& visited_indices_first,
               const VisitedIndicesIterator& visited_indices_last,
               const IndexType&              max_capacity = common::infinity<IndexType>())
      : WithMemory(BoundType{centroid_features_query_first, centroid_features_query_last},
                   visited_indices_first,
                   visited_indices_last,
                   max_capacity) {}

    // A buffer that owns its visited set points at its own copy; one that reads the caller's keeps pointing at it.
    // The traversers take the buffer by value and return it, so both are moved at least twice per query.
    WithMemory(const WithMemory& other);

    WithMemory(WithMemory&& other) noexcept(std::is_nothrow_move_constructible_v<VisitedIndices>);

    // Not assignable, like the reference-holding buffer it replaces: an assigned buffer would have to decide
    // whether to keep its own query or the other's.
    WithMemory& operator=(const WithMemory&) = delete;

    WithMemory& operator=(WithMemory&&) = delete;

    // `squared_distance_candidate` is what the bound reported: the squared distance to the query.
    void update_impl(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        // consider an update only if the candidate hasnt been visited
        const bool is_not_visited = visited_indices_ptr_->find(index_candidate) == visited_indices_ptr_->end();

        if (is_not_visited) {
            this->try_update_static_buffers(index_candidate, squared_distance_candidate);
        }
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
                             std::optional<OptionalType>& current_is_visited) {
        ffcl::common::ignore_parameters(samples_range_last);

        this->scan_indices(indices_range_first,
                           indices_range_last,
                           samples_range_first,
                           n_features,
                           current_is_visited);
    }

  private:
    // whether the visited set is the buffer's own copy rather than the caller's
    bool owns_visited_indices() const {
        return visited_indices_ptr_ == &visited_indices_;
    }

    VisitedIndices visited_indices_;
    // the set that is read: `visited_indices_` for an owning buffer, the caller's otherwise
    const VisitedIndices* visited_indices_ptr_;
};

template <typename DistancesIterator, typename Bound, typename VisitedIndices>
WithMemory<DistancesIterator, Bound, VisitedIndices>::WithMemory(const WithMemory& other)
  : StaticBuffer<WithMemory<DistancesIterator, Bound, VisitedIndices>>(other)
  , visited_indices_{other.visited_indices_}
  , visited_indices_ptr_{other.owns_visited_indices() ? &visited_indices_ : other.visited_indices_ptr_} {}

template <typename DistancesIterator, typename Bound, typename VisitedIndices>
WithMemory<DistancesIterator, Bound, VisitedIndices>::WithMemory(WithMemory&& other) noexcept(
    std::is_nothrow_move_constructible_v<VisitedIndices>)
  : StaticBuffer<WithMemory<DistancesIterator, Bound, VisitedIndices>>(std::move(other))
  , visited_indices_{std::move(other.visited_indices_)}
  , visited_indices_ptr_{other.owns_visited_indices() ? &visited_indices_ : other.visited_indices_ptr_} {}

// Declare and define a static_base_traits specialization for WithMemory:
template <typename DistancesIterator, typename Bound, typename VisitedIndices>
struct static_base_traits<WithMemory<DistancesIterator, Bound, VisitedIndices>>
  : static_base_traits_defaults<WithMemory<DistancesIterator, Bound, VisitedIndices>,
                                Bound,
                                DistancesIterator,
                                /*RanksBySquaredDistance=*/true> {};

// The deduction guides. A capacity, a visited set or a pair of iterators over visited indices can follow the
// query. A capacity is an integral value and keeps the default `std::unordered_set<std::size_t>`; a visited set is
// anything else and gives its own type, whether it is passed as an lvalue (read where it is) or as an rvalue (moved
// into the buffer); a pair of iterators fills a `std::unordered_set<std::size_t>` owned by the buffer.

template <typename T>
using enable_if_capacity_t = std::enable_if_t<std::is_integral_v<T>, bool>;

template <typename T>
using enable_if_visited_indices_t = std::enable_if_t<!std::is_integral_v<T>, bool>;

template <typename Bound>
WithMemory(Bound&&) -> WithMemory<typename Bound::IteratorType, Bound, std::unordered_set<std::size_t>>;

template <typename Bound, typename Index, enable_if_capacity_t<Index> = true>
WithMemory(Bound&&, const Index&) -> WithMemory<typename Bound::IteratorType, Bound, std::unordered_set<std::size_t>>;

template <typename Bound, typename VisitedIndices, enable_if_visited_indices_t<VisitedIndices> = true>
WithMemory(Bound&&, const VisitedIndices&) -> WithMemory<typename Bound::IteratorType, Bound, VisitedIndices>;

template <typename Bound, typename VisitedIndices, typename Index, enable_if_capacity_t<Index> = true>
WithMemory(Bound&&, const VisitedIndices&, const Index&)
    -> WithMemory<typename Bound::IteratorType, Bound, VisitedIndices>;

template <typename Bound, typename VisitedIndicesIterator, enable_if_visited_indices_t<VisitedIndicesIterator> = true>
WithMemory(Bound&&, const VisitedIndicesIterator&, const VisitedIndicesIterator&)
    -> WithMemory<typename Bound::IteratorType, Bound, std::unordered_set<std::size_t>>;

template <typename Bound, typename VisitedIndicesIterator, typename Index>
WithMemory(Bound&&, const VisitedIndicesIterator&, const VisitedIndicesIterator&, const Index&)
    -> WithMemory<typename Bound::IteratorType, Bound, std::unordered_set<std::size_t>>;

template <typename DistancesIterator>
WithMemory(const DistancesIterator&, const DistancesIterator&)
    -> WithMemory<DistancesIterator,
                  datastruct::bounds::UnboundedBallView<DistancesIterator>,
                  std::unordered_set<std::size_t>>;

template <typename DistancesIterator, typename Index, enable_if_capacity_t<Index> = true>
WithMemory(const DistancesIterator&, const DistancesIterator&, const Index&)
    -> WithMemory<DistancesIterator,
                  datastruct::bounds::UnboundedBallView<DistancesIterator>,
                  std::unordered_set<std::size_t>>;

template <typename DistancesIterator, typename VisitedIndices, enable_if_visited_indices_t<VisitedIndices> = true>
WithMemory(const DistancesIterator&, const DistancesIterator&, const VisitedIndices&)
    -> WithMemory<DistancesIterator, datastruct::bounds::UnboundedBallView<DistancesIterator>, VisitedIndices>;

template <typename DistancesIterator, typename VisitedIndices, typename Index, enable_if_capacity_t<Index> = true>
WithMemory(const DistancesIterator&, const DistancesIterator&, const VisitedIndices&, const Index&)
    -> WithMemory<DistancesIterator, datastruct::bounds::UnboundedBallView<DistancesIterator>, VisitedIndices>;

template <typename DistancesIterator,
          typename VisitedIndicesIterator,
          enable_if_visited_indices_t<VisitedIndicesIterator> = true>
WithMemory(const DistancesIterator&,
           const DistancesIterator&,
           const VisitedIndicesIterator&,
           const VisitedIndicesIterator&) -> WithMemory<DistancesIterator,
                                                        datastruct::bounds::UnboundedBallView<DistancesIterator>,
                                                        std::unordered_set<std::size_t>>;

template <typename DistancesIterator, typename VisitedIndicesIterator, typename Index>
WithMemory(const DistancesIterator&,
           const DistancesIterator&,
           const VisitedIndicesIterator&,
           const VisitedIndicesIterator&,
           const Index&) -> WithMemory<DistancesIterator,
                                       datastruct::bounds::UnboundedBallView<DistancesIterator>,
                                       std::unordered_set<std::size_t>>;

}  // namespace ffcl::search::buffer
