#pragma once

#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <optional>
#include <span>

namespace ffcl::search::buffer {

// The k nearest neighbours of a query, in no particular order.
//
//     auto buffer = Unsorted(row(samples, query_index), k);                     // no bound
//     auto buffer = Unsorted(datastruct::bounds::Ball(row(samples, q), r), k);  // inside a radius
template <datastruct::bounds::query_bound Bound>
class Unsorted : public StaticBuffer<Unsorted<Bound>> {
  public:
    using BaseType  = StaticBuffer<Unsorted<Bound>>;
    using BoundType = Bound;
    using IndexType = typename BaseType::IndexType;

    using DistanceType = typename BaseType::DistanceType;

    explicit Unsorted(BoundType bound, IndexType max_capacity = kUnlimitedCapacity)
      : BaseType(bound, max_capacity) {}

    // a query without a bound
    explicit Unsorted(typename BoundType::CentroidType query, IndexType max_capacity = kUnlimitedCapacity)
        requires std::constructible_from<BoundType, typename BoundType::CentroidType>
      : Unsorted(BoundType(query), max_capacity) {}

    void update_impl(const IndexType& index_candidate, const DistanceType& squared_distance_candidate) {
        this->try_update_static_buffers(index_candidate, squared_distance_candidate);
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
    void partial_search_impl(const Indices& indices, const Samples& samples, std::optional<OptionalType>&) {
        partial_search_impl(indices, samples);
    }
};

template <typename Bound>
struct static_base_traits<Unsorted<Bound>> : static_base_traits_defaults<Bound, /*RanksBySquaredDistance=*/true> {};

template <typename T, std::size_t N>
Unsorted(std::span<T, N>) -> Unsorted<datastruct::bounds::UnboundedBall<std::remove_cv_t<T>, N>>;

template <typename T, std::size_t N, typename Index>
Unsorted(std::span<T, N>, Index) -> Unsorted<datastruct::bounds::UnboundedBall<std::remove_cv_t<T>, N>>;

template <datastruct::bounds::query_bound Bound>
Unsorted(Bound) -> Unsorted<Bound>;

template <datastruct::bounds::query_bound Bound, typename Index>
Unsorted(Bound, Index) -> Unsorted<Bound>;

}  // namespace ffcl::search::buffer
