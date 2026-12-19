#pragma once

#include "ffcl/search/Traverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <memory>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::datastruct::mst {

template <typename Value>
class CoreDistancesArray {
  public:
    CoreDistancesArray(std::size_t size) noexcept;

    Value& operator[](std::size_t index);

    const Value& operator[](std::size_t index) const;

    auto data() -> Value*;

    auto data() const -> const Value*;

    auto size() const -> std::size_t;

  private:
    std::unique_ptr<Value[]> data_;
    std::size_t              size_;
};

template <typename Value>
CoreDistancesArray<Value>::CoreDistancesArray(std::size_t size) noexcept
  : data_{std::make_unique<Value[]>(size)}
  , size_{size} {}

template <typename Value>
Value& CoreDistancesArray<Value>::operator[](std::size_t index) {
    return data_[index];
}

template <typename Value>
const Value& CoreDistancesArray<Value>::operator[](std::size_t index) const {
    return data_[index];
}

template <typename Value>
auto CoreDistancesArray<Value>::data() -> Value* {
    return data_.get();
}

template <typename Value>
auto CoreDistancesArray<Value>::data() const -> const Value* {
    return data_.get();
}

template <typename Value>
auto CoreDistancesArray<Value>::size() const -> std::size_t {
    return size_;
}

// Core distance of every sample: the distance to its k-th nearest neighbour. The sample itself is one of the
// k candidates, so `k_nearest_neighbors = k` yields the distance to the (k-1)-th other sample.
//
// The kNN queries are independent and are parallelised when the library is compiled with
// `-DTHREADS_ENABLED=true` (same convention as `datastruct::PairwiseDistanceMatrix`).
template <typename Traverser>
auto make_static_core_distances(const Traverser& traverser, const typename Traverser::IndexType& k_nearest_neighbors)
    -> CoreDistancesArray<typename Traverser::DataType> {
    static_assert(search::is_traverser_v<Traverser>, "make_static_core_distances: Traverser must be a traverser.");

    using DataType = typename Traverser::DataType;

    auto core_distances = CoreDistancesArray<DataType>(traverser.n_samples());

    // Query the samples in tree order rather than in index order. The datasets are shuffled, so in index
    // order consecutive queries jump across the tree; the leaves are contiguous in the index array, so in
    // tree order consecutive queries walk the same nodes. The results are stored by sample index either
    // way, so nothing depends on the order.
    const auto index_range = traverser.indexer().samples_in_tree_order();

    const auto n_queries = index_range.size();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (std::ptrdiff_t query_index = 0; query_index < static_cast<std::ptrdiff_t>(n_queries); ++query_index) {
        const auto sample_index = static_cast<std::size_t>(index_range[query_index]);

        auto nn_buffer_query = search::buffer::Unsorted(traverser.features_range_first(sample_index),
                                                        traverser.features_range_last(sample_index),
                                                        k_nearest_neighbors);

        core_distances[sample_index] = traverser(std::move(nn_buffer_query)).furthest_distance();
    }
    return core_distances;
}

// Same as above but returns the squared core distances, which is what the squared-distance Boruvka pass needs.
template <typename Traverser>
auto make_squared_core_distances(const Traverser& traverser, const typename Traverser::IndexType& k_nearest_neighbors)
    -> CoreDistancesArray<typename Traverser::DataType> {
    auto core_distances = make_static_core_distances(traverser, k_nearest_neighbors);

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
      : squared_core_distances{n_samples}
      , neighbors(n_samples * neighbors_per_sample)
      , n_neighbors{neighbors_per_sample} {}

    CoreDistancesArray<DataType> squared_core_distances;
    // The `n_neighbors` nearest samples of every sample, the sample itself included.
    std::vector<IndexType> neighbors;
    std::size_t            n_neighbors;
};

// The squared core distances, and the neighbours they were computed from.
template <typename Traverser>
auto make_squared_core_distance_neighborhood(const Traverser&                     traverser,
                                             const typename Traverser::IndexType& k_nearest_neighbors)
    -> SquaredCoreDistanceNeighborhood<typename Traverser::IndexerType> {
    static_assert(search::is_traverser_v<Traverser>,
                  "make_squared_core_distance_neighborhood: Traverser must be a traverser.");

    using DataType  = typename Traverser::DataType;
    using IndexType = typename Traverser::IndexType;

    // At least two neighbours, so that every sample has one other sample to offer an edge to even when
    // k = 1, whose core distance is zero.
    const std::size_t n_neighbors = std::max<std::size_t>(2, k_nearest_neighbors);

    auto neighborhood =
        SquaredCoreDistanceNeighborhood<typename Traverser::IndexerType>(traverser.n_samples(), n_neighbors);

    const auto index_range = traverser.indexer().samples_in_tree_order();
    const auto n_queries   = index_range.size();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64)
#endif
    for (std::ptrdiff_t query_position = 0; query_position < static_cast<std::ptrdiff_t>(n_queries); ++query_position) {
        const auto sample_index = static_cast<std::size_t>(index_range[query_position]);

        auto buffer = search::buffer::Unsorted(traverser.features_range_first(sample_index),
                                               traverser.features_range_last(sample_index),
                                               n_neighbors);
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
