#pragma once

// The n-th nearest reference of a query, among a set of references.
//
// The k-medoids utilities need the nearest, the second nearest and the third nearest medoid of every
// sample, as indices and as distances, from the samples and from a precomputed distance matrix. That was
// twelve copies of the same ranking loop. It is one algorithm here: `NthNearest<N>` keeps the N best
// candidates seen so far in a fixed array, so the loop is a single scan with no allocation and no heap.
//
// Tie rule: ties take consecutive ranks in position order. Two references at the same distance are the
// first and the second nearest, not the first and the third. That is the plain meaning of "n-th nearest"
// and it is what Hamerly's lower bound and the FasterPAM/FasterMSC rescans expect.

#include "ffcl/common/Constraints.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::common::algorithms {

// One ranked reference: its position in the reference list and its distance to the query.
template <feature_value Distance>
struct NearestReference {
    std::size_t index = 0;
    Distance    distance{};
};

// The N nearest references of one query. `offer` is called once per reference, in position order.
template <std::size_t N, feature_value Distance>
    requires(N > 0)
class NthNearest {
  public:
    NthNearest() {
        distances_.fill(std::numeric_limits<Distance>::max());
    }

    void offer(std::size_t position, const Distance& distance) {
        // A candidate only enters when there is room or it beats the current worst. The comparison is
        // strict, so a tie with the worst keeps the earlier position.
        if (size_ == N && !(distance < distances_[N - 1])) {
            return;
        }
        auto insert_at = size_ < N ? size_ : N - 1;

        // Shift the worse candidates down. A tie does not shift, which puts the later position after the
        // earlier one.
        while (insert_at > 0 && distance < distances_[insert_at - 1]) {
            indices_[insert_at]   = indices_[insert_at - 1];
            distances_[insert_at] = distances_[insert_at - 1];
            --insert_at;
        }
        indices_[insert_at]   = position;
        distances_[insert_at] = distance;

        if (size_ < N) {
            ++size_;
        }
    }

    auto size() const -> std::size_t {
        return size_;
    }

    // Rank 0 is the nearest.
    auto index(std::size_t rank) const -> std::size_t {
        return indices_[rank];
    }

    auto distance(std::size_t rank) const -> Distance {
        return distances_[rank];
    }

    auto nearest() const -> NearestReference<Distance> {
        return {indices_[0], distances_[0]};
    }

  private:
    std::array<std::size_t, N> indices_{};
    std::array<Distance, N>    distances_{};
    std::size_t                size_ = 0;
};

// The N-th nearest reference (N fixed at compile time) of a query, given a callable that returns the
// distance to the reference at a position.
template <std::size_t N, typename DistanceOf>
    requires std::invocable<const DistanceOf&, std::size_t> &&
             feature_value<std::invoke_result_t<const DistanceOf&, std::size_t>>
auto nth_nearest_reference(std::size_t n_references, const DistanceOf& distance_of)
    -> NearestReference<std::decay_t<decltype(distance_of(std::size_t{0}))>> {
    using Distance = std::decay_t<decltype(distance_of(std::size_t{0}))>;

    auto ranking = NthNearest<N, Distance>{};

    for (std::size_t position = 0; position < n_references; ++position) {
        ranking.offer(position, distance_of(position));
    }
    return {ranking.index(N - 1), ranking.distance(N - 1)};
}

// The same with the rank decided at run time. This is the bridge the public `nth_closest` parameters use.
template <typename DistanceOf>
    requires std::invocable<const DistanceOf&, std::size_t> &&
             feature_value<std::invoke_result_t<const DistanceOf&, std::size_t>>
auto nth_nearest_reference(std::size_t nth, std::size_t n_references, const DistanceOf& distance_of)
    -> NearestReference<std::decay_t<decltype(distance_of(std::size_t{0}))>> {
    switch (nth) {
        case 1:
            return nth_nearest_reference<1>(n_references, distance_of);
        case 2:
            return nth_nearest_reference<2>(n_references, distance_of);
        case 3:
            return nth_nearest_reference<3>(n_references, distance_of);
        default:
            // The public entry points validate the rank before they get here; anything above three is
            // computed with a run-time sized ranking instead of failing.
            break;
    }
    using Distance = std::decay_t<decltype(distance_of(std::size_t{0}))>;

    auto ranking = NthNearest<4, Distance>{};
    for (std::size_t position = 0; position < n_references; ++position) {
        ranking.offer(position, distance_of(position));
    }
    // for ranks above three, fall back to a full sort of the distances
    auto best = NearestReference<Distance>{};
    best.distance = std::numeric_limits<Distance>::max();

    auto order = std::vector<std::pair<Distance, std::size_t>>{};
    order.reserve(n_references);
    for (std::size_t position = 0; position < n_references; ++position) {
        order.emplace_back(distance_of(position), position);
    }
    std::sort(order.begin(), order.end());
    best.index    = order[nth - 1].second;
    best.distance = order[nth - 1].first;
    return best;
}

}  // namespace ffcl::common::algorithms
