#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/Finite.hpp"

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include "ffcl/datastruct/UnionFind.hpp"

#include "ffcl/search/TreeTraverser.hpp"

#include <stdexcept>
#include <utility>

namespace ffcl::search {

template <typename ReferenceIndexer>
class Searcher {
  public:
    using IndexerType = ReferenceIndexer;

    static_assert(common::is_tree_index_v<ReferenceIndexer>,
                  "ReferenceIndexer must provide IndexType, DataType, the iterator types, NodePtr, n_samples(), "
                  "n_features(), root() and features_range_first()/last()");

    using IndexType = typename ReferenceIndexer::IndexType;
    using DataType  = typename ReferenceIndexer::DataType;

    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    using IndicesIteratorType = typename ReferenceIndexer::IndicesIteratorType;
    using SamplesIteratorType = typename ReferenceIndexer::SamplesIteratorType;

    static_assert(common::is_iterator<IndicesIteratorType>::value, "IndicesIteratorType is not an iterator");
    static_assert(common::is_iterator<SamplesIteratorType>::value, "SamplesIteratorType is not an iterator");

    using NodePtr = typename ReferenceIndexer::NodePtr;

    static_assert(common::is_raw_or_smart_ptr<NodePtr>, "NodePtr is not a raw or smart pointer");

    explicit Searcher(const ReferenceIndexer& reference_indexer);

    explicit Searcher(ReferenceIndexer&& reference_indexer) noexcept;

    std::size_t n_samples() const;

    std::size_t n_features() const;

    constexpr auto begin() const;

    constexpr auto end() const;

    constexpr auto cbegin() const;

    constexpr auto cend() const;

    constexpr auto root() const;

    constexpr auto indexer() const -> const IndexerType& {
        return tree_traverser_.indexer();
    }

    constexpr auto features_range_first(std::size_t sample_index) const;

    constexpr auto features_range_last(std::size_t sample_index) const;

    template <typename ForwardedBuffer,
              typename std::enable_if_t<!common::is_iterable_v<ForwardedBuffer> &&
                                            common::is_crtp_of<ForwardedBuffer, buffer::StaticBuffer>::value,
                                        bool> = true>
    ForwardedBuffer operator()(ForwardedBuffer&& forwarded_buffer) const;

    template <
        typename ForwardedBufferBatch,
        typename std::enable_if_t<common::is_iterable_of_static_base<ForwardedBufferBatch, buffer::StaticBuffer>::value,
                                  bool> = true>
    ForwardedBufferBatch operator()(ForwardedBufferBatch&& forwarded_buffer_batch) const;

    template <typename QueryIndexer>
    auto dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                           const datastruct::UnionFind<IndexType>& union_find_const_ref,
                           const DataType*                         squared_core_distances_ptr) const;

    template <typename QueryIndexer, typename EdgesBuffer>
    void dtt_shortest_edge(const QueryIndexer&         query_indexer,
                           const std::vector<NodePtr>& query_nodes,
                           EdgesBuffer&                edge_buffer) const;

    // The same step over subtrees of the indexer this searcher owns, which is what the parallel Boruvka
    // pass hands out.
    template <typename EdgesBuffer>
    void dtt_shortest_edge(const std::vector<NodePtr>& query_nodes, EdgesBuffer& edge_buffer) const;

  private:
    // Throws `std::invalid_argument` when the query point has a NaN or infinite coordinate: it has no
    // nearest neighbour, and a NaN never compares below a bound, so the search would return an arbitrary
    // answer (O(d) per query).
    template <typename Buffer>
    static void validate_finite_query(const Buffer& buffer);

    TreeTraverser<ReferenceIndexer> tree_traverser_;
};

template <typename ReferenceIndexer>
Searcher(ReferenceIndexer) -> Searcher<ReferenceIndexer>;

template <typename ReferenceIndexer>
Searcher<ReferenceIndexer>::Searcher(const ReferenceIndexer& reference_indexer)
  : tree_traverser_{reference_indexer} {}

template <typename ReferenceIndexer>
Searcher<ReferenceIndexer>::Searcher(ReferenceIndexer&& reference_indexer) noexcept
  : tree_traverser_{std::move(reference_indexer)} {}

template <typename ReferenceIndexer>
std::size_t Searcher<ReferenceIndexer>::n_samples() const {
    return tree_traverser_.n_samples();
}

template <typename ReferenceIndexer>
std::size_t Searcher<ReferenceIndexer>::n_features() const {
    return tree_traverser_.n_features();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::begin() const {
    return tree_traverser_.cbegin();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::end() const {
    return tree_traverser_.cend();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::cbegin() const {
    return tree_traverser_.cbegin();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::cend() const {
    return tree_traverser_.cend();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::root() const {
    return tree_traverser_.root();
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::features_range_first(std::size_t sample_index) const {
    return tree_traverser_.features_range_first(sample_index);
}

template <typename ReferenceIndexer>
constexpr auto Searcher<ReferenceIndexer>::features_range_last(std::size_t sample_index) const {
    return tree_traverser_.features_range_last(sample_index);
}

template <typename ReferenceIndexer>
template <typename ForwardedBuffer,
          typename std::enable_if_t<!common::is_iterable_v<ForwardedBuffer> &&
                                        common::is_crtp_of<ForwardedBuffer, buffer::StaticBuffer>::value,
                                    bool>>
ForwardedBuffer Searcher<ReferenceIndexer>::operator()(ForwardedBuffer&& forwarded_buffer) const {
#if FFCL_VALIDATE_INPUT == 1
    validate_finite_query(forwarded_buffer);
#endif

    return tree_traverser_(std::forward<ForwardedBuffer>(forwarded_buffer));
}

template <typename ReferenceIndexer>
template <typename ForwardedBufferBatch,
          typename std::
              enable_if_t<common::is_iterable_of_static_base<ForwardedBufferBatch, buffer::StaticBuffer>::value, bool>>
ForwardedBufferBatch Searcher<ReferenceIndexer>::operator()(ForwardedBufferBatch&& forwarded_buffer_batch) const {
#if FFCL_VALIDATE_INPUT == 1
    for (const auto& buffer : forwarded_buffer_batch) {
        validate_finite_query(buffer);
    }
#endif
    // forward to the traverser, the same way the single query does
    return tree_traverser_(std::forward<ForwardedBufferBatch>(forwarded_buffer_batch));
}

template <typename ReferenceIndexer>
template <typename Buffer>
void Searcher<ReferenceIndexer>::validate_finite_query(const Buffer& buffer) {
    for (auto value_it = buffer.centroid_begin(); value_it != buffer.centroid_end(); ++value_it) {
        if (!common::is_finite_value(*value_it)) {
            throw std::invalid_argument(
                "FFCL: a query coordinate is NaN or infinite. Filter non-finite queries before searching; see "
                "the 'Non-finite input' section of the README.");
        }
    }
}

template <typename ReferenceIndexer>
template <typename QueryIndexer>
auto Searcher<ReferenceIndexer>::dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                                                   const datastruct::UnionFind<IndexType>& union_find_const_ref,
                                                   const DataType* squared_core_distances_ptr) const {
    return tree_traverser_.dtt_shortest_edge(query_indexer, union_find_const_ref, squared_core_distances_ptr);
}

template <typename ReferenceIndexer>
template <typename QueryIndexer, typename EdgesBuffer>
void Searcher<ReferenceIndexer>::dtt_shortest_edge(const QueryIndexer&         query_indexer,
                                                   const std::vector<NodePtr>& query_nodes,
                                                   EdgesBuffer&                edge_buffer) const {
    tree_traverser_.dtt_shortest_edge(query_indexer, query_nodes, edge_buffer);
}

template <typename ReferenceIndexer>
template <typename EdgesBuffer>
void Searcher<ReferenceIndexer>::dtt_shortest_edge(const std::vector<NodePtr>& query_nodes,
                                                   EdgesBuffer&                edge_buffer) const {
    tree_traverser_.dtt_shortest_edge(indexer(), query_nodes, edge_buffer);
}

}  // namespace ffcl::search