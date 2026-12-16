#pragma once

#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"  // for Edge, make_edge

#include <iterator>
#include <memory>  // std::addressof
#include <tuple>
#include <unordered_map>

namespace ffcl::search::algorithms {

template <typename IndicesIterator,
          typename SamplesIterator,
          typename OtherIndicesIterator,
          typename OtherSamplesIterator>
auto simple_dual_set_shortest_edge(
    const IndicesIterator&                                                                   indices_range_first,
    const IndicesIterator&                                                                   indices_range_last,
    const SamplesIterator&                                                                   samples_range_first,
    const SamplesIterator&                                                                   samples_range_last,
    std::size_t                                                                              n_features,
    const OtherIndicesIterator&                                                              other_indices_range_first,
    const OtherIndicesIterator&                                                              other_indices_range_last,
    const OtherSamplesIterator&                                                              other_samples_range_first,
    const OtherSamplesIterator&                                                              other_samples_range_last,
    std::size_t                                                                              other_n_features,
    const datastruct::mst::Edge<typename std::iterator_traits<IndicesIterator>::value_type,
                                typename std::iterator_traits<SamplesIterator>::value_type>& initial_shortest_edge =
        datastruct::mst::make_edge(common::infinity<typename std::iterator_traits<IndicesIterator>::value_type>(),
                                   common::infinity<typename std::iterator_traits<IndicesIterator>::value_type>(),
                                   common::infinity<typename std::iterator_traits<SamplesIterator>::value_type>()))
    -> datastruct::mst::Edge<typename std::iterator_traits<IndicesIterator>::value_type,
                             typename std::iterator_traits<SamplesIterator>::value_type> {
    common::ignore_parameters(samples_range_last, other_samples_range_last);

    auto shortest_edge = initial_shortest_edge;

    for (auto index_it = indices_range_first; index_it != indices_range_last; ++index_it) {
        const auto sample_first = samples_range_first + (*index_it) * n_features;

        for (auto other_index_it = other_indices_range_first; other_index_it != other_indices_range_last;
             ++other_index_it) {
            const auto other_sample_first = other_samples_range_first + (*other_index_it) * other_n_features;

            // A sample is not paired with itself: the same storage, when both sets index one dataset. Two distinct
            // samples at distance zero (duplicates) are a pair like any other.
            if (static_cast<const void*>(std::addressof(*sample_first)) ==
                static_cast<const void*>(std::addressof(*other_sample_first))) {
                continue;
            }
            const auto samples_distance =
                common::math::heuristics::auto_distance(sample_first,
                                                        sample_first + n_features,
                                                        other_sample_first,
                                                        other_sample_first + other_n_features);

            if (samples_distance < std::get<2>(shortest_edge)) {
                shortest_edge = datastruct::mst::make_edge(*index_it, *other_index_it, samples_distance);
            }
        }
    }
    return shortest_edge;
}

}  // namespace ffcl::search::algorithms
