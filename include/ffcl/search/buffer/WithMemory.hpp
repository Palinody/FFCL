#pragma once

#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <unordered_set>

namespace ffcl::search::buffer {

// The k nearest neighbours of a query among the samples not yet visited. The visited set is either owned by the
// buffer or a reference to the caller's (DBSCAN's frontier expansion shares one set across queries).
template <datastruct::bounds::query_bound Bound, typename VisitedIndices = std::unordered_set<std::size_t>>
class WithMemory : public StaticBuffer<WithMemory<Bound, VisitedIndices>> {
  public:
    using BaseType  = StaticBuffer<WithMemory<Bound, VisitedIndices>>;
    using BoundType = Bound;
    using IndexType = typename BaseType::IndexType;

    using DistanceType = typename BaseType::DistanceType;

    // a buffer with an empty visited set of its own
    explicit WithMemory(BoundType bound, IndexType max_capacity = kUnlimitedCapacity)
      : BaseType(bound, max_capacity)
      , visited_indices_{}
      , visited_indices_ref_{visited_indices_} {}

    // a buffer reading the caller's visited set, which must outlive it
    WithMemory(BoundType bound, const VisitedIndices& visited_indices, IndexType max_capacity = kUnlimitedCapacity)
      : BaseType(bound, max_capacity)
      , visited_indices_{}
      , visited_indices_ref_{visited_indices} {}

    // a buffer owning the given visited set
    WithMemory(BoundType bound, VisitedIndices&& visited_indices, IndexType max_capacity = kUnlimitedCapacity)
      : BaseType(bound, max_capacity)
      , visited_indices_{std::move(visited_indices)}
      , visited_indices_ref_{visited_indices_} {}

    WithMemory(const WithMemory& other)
      : BaseType(other)
      , visited_indices_{other.visited_indices_}
      , visited_indices_ref_{other.owns_visited_indices() ? std::cref(visited_indices_) : other.visited_indices_ref_} {}

    WithMemory(WithMemory&& other) noexcept
      : BaseType(std::move(other))
      , visited_indices_{std::move(other.visited_indices_)}
      , visited_indices_ref_{other.owns_visited_indices() ? std::cref(visited_indices_) : other.visited_indices_ref_} {}

    WithMemory& operator=(const WithMemory&) = delete;
    WithMemory& operator=(WithMemory&&)      = delete;

    void update_impl(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        if (!visited_indices_ref_.get().contains(index_candidate)) {
            this->try_update_static_buffers(index_candidate, squared_distance_candidate);
        }
    }

    template <typename OptionalType>
    void update_impl(const IndexType&    index_candidate,
                     const DistanceType& squared_distance_candidate,
                     std::optional<OptionalType>&) {
        update_impl(index_candidate, squared_distance_candidate);
    }

    template <indices_span Indices, samples_view Samples>
    void partial_search_impl(const Indices& indices, const Samples& samples) {
        this->scan_indices(indices, samples);
    }

    template <indices_span Indices, samples_view Samples, typename OptionalType>
    void partial_search_impl(const Indices&               indices,
                             const Samples&               samples,
                             std::optional<OptionalType>& shared_value) {
        this->scan_indices(indices, samples, shared_value);
    }

  private:
    bool owns_visited_indices() const {
        return &visited_indices_ref_.get() == &visited_indices_;
    }

    VisitedIndices                               visited_indices_;
    std::reference_wrapper<const VisitedIndices> visited_indices_ref_;
};

template <typename Bound, typename VisitedIndices>
struct static_base_traits<WithMemory<Bound, VisitedIndices>>
  : static_base_traits_defaults<Bound, /*RanksBySquaredDistance=*/true> {};

template <datastruct::bounds::query_bound Bound>
WithMemory(Bound) -> WithMemory<Bound>;

template <datastruct::bounds::query_bound Bound, std::integral Index>
WithMemory(Bound, Index) -> WithMemory<Bound>;

template <datastruct::bounds::query_bound Bound, typename VisitedIndices>
requires(!std::integral<std::remove_cvref_t<VisitedIndices>>) WithMemory(Bound, VisitedIndices&&)
    -> WithMemory<Bound, std::remove_cvref_t<VisitedIndices>>;

template <datastruct::bounds::query_bound Bound, typename VisitedIndices, std::integral Index>
WithMemory(Bound, VisitedIndices&&, Index) -> WithMemory<Bound, std::remove_cvref_t<VisitedIndices>>;

}  // namespace ffcl::search::buffer
