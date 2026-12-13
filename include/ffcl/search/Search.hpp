#pragma once

#include "ffcl/common/math/Finite.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/search/TreeTraverser.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ffcl::search {

// The searches over a reference indexer (a `KDTree`). A thin front of `TreeTraverser`.
//
//     auto searcher = search::Searcher(tree);
//     auto buffer   = searcher(search::buffer::Unsorted(searcher.features(query_index), k));
template <tree_indexer ReferenceIndexer>
class Searcher {
  public:
    using IndexerType     = ReferenceIndexer;
    using IndexType       = typename ReferenceIndexer::IndexType;
    using DataType        = typename ReferenceIndexer::DataType;
    using IndicesSpanType = typename ReferenceIndexer::IndicesSpanType;
    using SamplesViewType = typename ReferenceIndexer::SamplesViewType;
    using NodePtr         = typename ReferenceIndexer::NodePtr;

    explicit Searcher(const ReferenceIndexer& reference_indexer)
      : tree_traverser_{reference_indexer} {}

    explicit Searcher(ReferenceIndexer&& reference_indexer) noexcept
      : tree_traverser_{std::move(reference_indexer)} {}

    std::size_t n_samples() const {
        return tree_traverser_.n_samples();
    }

    std::size_t n_features() const {
        return tree_traverser_.n_features();
    }

    auto samples() const -> const SamplesViewType& {
        return tree_traverser_.samples();
    }

    auto root() const {
        return tree_traverser_.root();
    }

    const auto& indexer() const {
        return tree_traverser_.indexer();
    }

    auto samples_in_tree_order() const -> IndicesSpanType {
        return tree_traverser_.indexer().samples_in_tree_order();
    }

    // The features of sample `sample_index` of the reference samples, with their static extent.
    auto features(std::size_t sample_index) const {
        return tree_traverser_.features(sample_index);
    }

    template <search_buffer Buffer>
    auto operator()(Buffer&& buffer) const {
        validate_finite_query(buffer);

        return tree_traverser_(std::forward<Buffer>(buffer));
    }

    template <search_buffer_batch Batch>
    auto operator()(Batch&& buffer_batch) const {
        for (const auto& buffer : buffer_batch) {
            validate_finite_query(buffer);
        }
        return tree_traverser_(std::forward<Batch>(buffer_batch));
    }

    template <typename QueryIndexer>
    auto dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                           const datastruct::UnionFind<IndexType>& union_find_const_ref,
                           const DataType*                         squared_core_distances_ptr) const {
        return tree_traverser_.dtt_shortest_edge(query_indexer, union_find_const_ref, squared_core_distances_ptr);
    }

    template <typename EdgesBuffer>
    void dtt_shortest_edge(const std::vector<NodePtr>& query_nodes, EdgesBuffer& edge_buffer) const {
        tree_traverser_.dtt_shortest_edge(query_nodes, edge_buffer);
    }

  private:
    // Throws `std::invalid_argument` when the query point has a NaN or infinite coordinate: it has no nearest
    // neighbour, and a NaN never compares below a bound, so the search would return an arbitrary answer
    // (O(d) per query).
    template <typename Buffer>
    static void validate_finite_query(const Buffer& buffer) {
#if FFCL_VALIDATE_INPUT == 1
        const auto query = buffer.centroid();

        for (const auto& value : query) {
            if (!common::is_finite_value(value)) {
                throw std::invalid_argument(
                    "FFCL: a query coordinate is NaN or infinite. Filter non-finite queries before searching; see "
                    "the 'Non-finite input' section of the README.");
            }
        }
#else
        (void)buffer;
#endif
    }

    TreeTraverser<ReferenceIndexer> tree_traverser_;
};

template <tree_indexer ReferenceIndexer>
Searcher(ReferenceIndexer) -> Searcher<ReferenceIndexer>;

}  // namespace ffcl::search
