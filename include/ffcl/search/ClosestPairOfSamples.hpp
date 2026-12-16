#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace ffcl::search::algorithms {

// The shortest edge between a sample `indices` lists in `samples` and a sample `other_indices` lists in
// `other_samples`, by brute force. A sample is never paired with itself (the same row of the same storage, when
// both sets index one dataset), but two distinct samples at the same position are an edge at distance zero. The
// search starts from `initial_shortest_edge` (an infinite edge by default).
template <indices_span          Indices,
          floating_samples_view Samples,
          indices_span          OtherIndices,
          floating_samples_view OtherSamples,
          typename IndexType = std::remove_cv_t<typename Indices::element_type>,
          typename DataType  = feature_type_t<Samples>>
auto simple_dual_set_shortest_edge(const Indices&                                    indices,
                                   const Samples&                                    samples,
                                   const OtherIndices&                               other_indices,
                                   const OtherSamples&                               other_samples,
                                   const datastruct::mst::Edge<IndexType, DataType>& initial_shortest_edge =
                                       datastruct::mst::make_infinity_edge<IndexType, DataType>())
    -> datastruct::mst::Edge<IndexType, DataType> {
    static_assert(std::same_as<feature_type_t<OtherSamples>, DataType>,
                  "simple_dual_set_shortest_edge: both sample sets must hold the same feature type.");

    auto shortest_edge = initial_shortest_edge;

    for (const auto index : indices) {
        const auto sample = row(samples, static_cast<std::size_t>(index));

        for (const auto other_index : other_indices) {
            const auto other_sample = row(other_samples, static_cast<std::size_t>(other_index));

            if (static_cast<const void*>(sample.data()) == static_cast<const void*>(other_sample.data())) {
                continue;
            }
            const auto samples_distance = common::math::heuristics::auto_distance(sample, other_sample);

            if (samples_distance < std::get<2>(shortest_edge)) {
                shortest_edge = datastruct::mst::make_edge(static_cast<IndexType>(index),
                                                           static_cast<IndexType>(other_index),
                                                           samples_distance);
            }
        }
    }
    return shortest_edge;
}

}  // namespace ffcl::search::algorithms
