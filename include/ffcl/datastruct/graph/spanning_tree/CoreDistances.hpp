#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/search/Traverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::datastruct::mst {

// The core distance of every sample, indexed by sample. A plain `std::vector`: the former `CoreDistancesArray`
// (a `std::unique_ptr<Value[]>` with a size) only re-implemented it.
template <typename Value>
using CoreDistances = std::vector<Value>;

// Core distance of every sample: the distance to its k-th nearest neighbour. The sample itself is one of the
// k candidates, so `k_nearest_neighbors = k` yields the distance to the (k-1)-th other sample.
//
// The kNN queries are independent and are parallelised when the library is compiled with
// `-DTHREADS_ENABLED=true` (same convention as `datastruct::PairwiseDistanceMatrix`).
template <search::traverser Traverser>
auto make_static_core_distances(const Traverser&                            traverser,
                                const typename Traverser::IndexType&        k_nearest_neighbors,
                                std::vector<typename Traverser::IndexType>* neighbours = nullptr)
    -> CoreDistances<typename Traverser::DataType> {
    using DataType  = typename Traverser::DataType;
    using IndexType = typename Traverser::IndexType;

    static_assert(floating_feature_value<DataType>, "core distances: the samples must be floating point.");

    auto core_distances = CoreDistances<DataType>(traverser.n_samples());

    // `neighbours`, when given, receives the k neighbours of every sample, k slots per sample (a slot the
    // query left empty holds the sample itself).
    if (neighbours) {
        neighbours->assign(traverser.n_samples() * k_nearest_neighbors, 0);
    }

    // Query the samples in tree order rather than in index order. The datasets are shuffled, so in index
    // order consecutive queries jump across the tree; the leaves are contiguous in the index array, so in
    // tree order consecutive queries walk the same nodes. The results are stored by sample index either
    // way, so nothing depends on the order.
    const auto index_range = traverser.samples_in_tree_order();

    const auto n_queries = index_range.size();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016).
    for (std::ptrdiff_t query_index = 0; query_index < static_cast<std::ptrdiff_t>(n_queries); ++query_index) {
        const auto sample_index = static_cast<std::size_t>(index_range[static_cast<std::size_t>(query_index)]);

        auto nn_buffer_query =
            search::buffer::Unsorted(traverser.features(sample_index), static_cast<std::size_t>(k_nearest_neighbors));

        const auto nn_buffer = traverser(std::move(nn_buffer_query));

        core_distances[sample_index] = nn_buffer.furthest_distance();

        if (neighbours) {
            const auto& indices = nn_buffer.indices_const_ref();

            for (std::size_t slot = 0; slot < k_nearest_neighbors; ++slot) {
                (*neighbours)[sample_index * k_nearest_neighbors + slot] =
                    slot < indices.size() ? indices[slot] : static_cast<IndexType>(sample_index);
            }
        }
    }
    return core_distances;
}

// Same as above but returns the squared core distances, which is what the squared-distance Boruvka pass needs.
template <search::traverser Traverser>
auto make_squared_core_distances(const Traverser&                            traverser,
                                 const typename Traverser::IndexType&        k_nearest_neighbors,
                                 std::vector<typename Traverser::IndexType>* neighbours = nullptr)
    -> CoreDistances<typename Traverser::DataType> {
    auto core_distances = make_static_core_distances(traverser, k_nearest_neighbors, neighbours);

    for (std::size_t sample_index = 0; sample_index < core_distances.size(); ++sample_index) {
        core_distances[sample_index] *= core_distances[sample_index];
    }
    return core_distances;
}

// The squared core distances together with the neighbours the queries found. Boruvka's first step, where
// every sample is its own component, is the same nearest-neighbour search, so keeping the neighbours lets
// that step be taken without searching the tree again.
template <typename Indexer>
struct SquaredCoreDistanceNeighborhood {
    using DataType  = typename Indexer::DataType;
    using IndexType = typename Indexer::IndexType;

    SquaredCoreDistanceNeighborhood(std::size_t n_samples, std::size_t neighbors_per_sample)
      : squared_core_distances(n_samples)
      , neighbors(n_samples * neighbors_per_sample)
      , n_neighbors{neighbors_per_sample} {}

    CoreDistances<DataType> squared_core_distances;
    // The `n_neighbors` nearest samples of every sample, the sample itself included.
    std::vector<IndexType> neighbors;
    std::size_t            n_neighbors;
};

// The squared core distances, and the neighbours they were computed from.
template <search::traverser Traverser>
auto make_squared_core_distance_neighborhood(const Traverser&                     traverser,
                                             const typename Traverser::IndexType& k_nearest_neighbors)
    -> SquaredCoreDistanceNeighborhood<typename Traverser::IndexerType> {
    using Indexer   = typename Traverser::IndexerType;
    using DataType  = typename Traverser::DataType;
    using IndexType = typename Traverser::IndexType;

    // At least two neighbours, so that every sample has one other sample to offer an edge to even when
    // k = 1, whose core distance is zero.
    const std::size_t n_neighbors = std::max<std::size_t>(2, k_nearest_neighbors);

    auto neighborhood = SquaredCoreDistanceNeighborhood<Indexer>(traverser.n_samples(), n_neighbors);

    const auto index_range = traverser.samples_in_tree_order();
    const auto n_queries   = index_range.size();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016).
    for (std::ptrdiff_t query_position = 0; query_position < static_cast<std::ptrdiff_t>(n_queries); ++query_position) {
        const auto sample_index = static_cast<std::size_t>(index_range[static_cast<std::size_t>(query_position)]);

        auto buffer = search::buffer::Unsorted(traverser.features(sample_index), n_neighbors);
        auto result = traverser(std::move(buffer));

        // the buffer ranks by squared distance, so the furthest of the kept neighbours is the k-th one.
        // With k = 1 the only neighbour of the core-distance query is the sample itself, at distance zero.
        const auto core_distance = k_nearest_neighbors > 1 ? result.furthest_distance() : static_cast<DataType>(0);

        neighborhood.squared_core_distances[sample_index] = static_cast<DataType>(core_distance * core_distance);

        auto indices = result.indices();
        // a query that found fewer samples than asked for still has to fill its slot, with the sample itself
        while (indices.size() < n_neighbors) {
            indices.emplace_back(static_cast<IndexType>(sample_index));
        }
        std::copy(indices.begin(),
                  indices.begin() + static_cast<std::ptrdiff_t>(n_neighbors),
                  neighborhood.neighbors.begin() + static_cast<std::ptrdiff_t>(sample_index * n_neighbors));
    }
    return neighborhood;
}

}  // namespace ffcl::datastruct::mst
