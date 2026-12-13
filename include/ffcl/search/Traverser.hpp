#pragma once

// The traversal strategies over a reference tree, as types.
//
// A traverser is what an algorithm takes when it needs to search a tree: it holds the indexer, answers the
// single-tree buffer query, and — for the dual-tree strategy — the dual-tree Boruvka step. The strategy is a
// template argument, so switching it costs nothing at run time and does not change the rest of the call site:
//
//     DualTreeTraverser<Indexer>    single-tree queries and the dual-tree shortest-edge step (the default)
//     SingleTreeTraverser<Indexer>  single-tree queries only
//
// Both are thin fronts over `search::Searcher`, which owns the `TreeTraverser` and validates the queries.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/search/Search.hpp"
#include "ffcl/search/TreeTraverser.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace ffcl::search {

// What an algorithm needs from a traverser: the indexer's types, its accessors, and the buffer query.
template <typename T>
concept traverser = requires(const T& traverser, std::size_t sample_index) {
    typename T::IndexerType;
    typename T::IndexType;
    typename T::DataType;
    typename T::IndicesSpanType;
    typename T::SamplesViewType;
    typename T::NodePtr;

    requires tree_indexer<typename T::IndexerType>;

    {traverser.n_samples()}->std::convertible_to<std::size_t>;
    {traverser.n_features()}->std::convertible_to<std::size_t>;
    {traverser.root()}->std::same_as<typename T::NodePtr>;
    {traverser.samples()}->std::same_as<const typename T::SamplesViewType&>;
    {traverser.indexer()}->std::same_as<const typename T::IndexerType&>;
    {traverser.features(sample_index)};
    {traverser.samples_in_tree_order()}->std::same_as<typename T::IndicesSpanType>;
};

// A traverser over exactly `Indexer`.
template <typename T, typename Indexer>
concept traverser_of = traverser<T> && std::same_as<typename T::IndexerType, Indexer>;

// The dual-tree strategy additionally answers the shortest outgoing edge of every component.
template <typename T>
concept dual_traverser = traverser<T> && requires(const T&                                            traverser,
                                                  const typename T::IndexerType&                      indexer,
                                                  const datastruct::UnionFind<typename T::IndexType>& union_find,
                                                  const typename T::DataType* squared_core_distances_ptr) {
    {traverser.dtt_shortest_edge(indexer, union_find, squared_core_distances_ptr)};
};

// The single-tree strategy: one search at a time, descending the reference tree against the buffer's bound.
template <tree_indexer Indexer>
class SingleTreeTraverser {
  public:
    using IndexerType     = Indexer;
    using IndexType       = typename Indexer::IndexType;
    using DataType        = typename Indexer::DataType;
    using IndicesSpanType = typename Indexer::IndicesSpanType;
    using SamplesViewType = typename Indexer::SamplesViewType;
    using NodePtr         = typename Indexer::NodePtr;

    // `IndexerType` above is the indexer this traverser carries: a template below takes the traverser alone and
    // pulls the indexer, and the types derived from it, out of the traverser.

    explicit SingleTreeTraverser(const Indexer& indexer);

    explicit SingleTreeTraverser(Indexer&& indexer) noexcept;

    auto n_samples() const -> std::size_t;

    auto n_features() const -> std::size_t;

    auto samples() const -> const SamplesViewType&;

    auto root() const -> NodePtr;

    auto indexer() const -> const IndexerType&;

    auto features(std::size_t sample_index) const;

    auto samples_in_tree_order() const -> IndicesSpanType;

    template <search_buffer Buffer>
    auto operator()(Buffer&& buffer) const;

    template <search_buffer_batch Batch>
    auto operator()(Batch&& buffer_batch) const;

  protected:
    Searcher<Indexer> searcher_;
};

// The dual-tree strategy: the same queries, plus the shortest-edge step that descends a query subtree against
// the reference subtree.
template <tree_indexer Indexer>
class DualTreeTraverser {
  public:
    using IndexerType     = Indexer;
    using IndexType       = typename Indexer::IndexType;
    using DataType        = typename Indexer::DataType;
    using IndicesSpanType = typename Indexer::IndicesSpanType;
    using SamplesViewType = typename Indexer::SamplesViewType;
    using NodePtr         = typename Indexer::NodePtr;

    // `IndexerType` above is the indexer this traverser carries: a template below takes the traverser alone and
    // pulls the indexer, and the types derived from it, out of the traverser.

    explicit DualTreeTraverser(const Indexer& indexer);

    explicit DualTreeTraverser(Indexer&& indexer) noexcept;

    auto n_samples() const -> std::size_t;

    auto n_features() const -> std::size_t;

    auto samples() const -> const SamplesViewType&;

    auto root() const -> NodePtr;

    auto indexer() const -> const IndexerType&;

    auto features(std::size_t sample_index) const;

    auto samples_in_tree_order() const -> IndicesSpanType;

    template <search_buffer Buffer>
    auto operator()(Buffer&& buffer) const;

    template <search_buffer_batch Batch>
    auto operator()(Batch&& buffer_batch) const;

    template <typename QueryIndexer>
    auto dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                           const datastruct::UnionFind<IndexType>& union_find_const_ref,
                           const DataType*                         squared_core_distances_ptr) const;

    template <typename EdgesBuffer>
    void dtt_shortest_edge(const std::vector<NodePtr>& query_nodes, EdgesBuffer& edge_buffer) const;

  private:
    Searcher<Indexer> searcher_;
};

template <tree_indexer Indexer>
SingleTreeTraverser(Indexer) -> SingleTreeTraverser<Indexer>;

template <tree_indexer Indexer>
DualTreeTraverser(Indexer) -> DualTreeTraverser<Indexer>;

// ---------------------------------------------------------------------------------------------------------------
// Single-tree
// ---------------------------------------------------------------------------------------------------------------

template <tree_indexer Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(const Indexer& indexer)
  : searcher_{indexer} {}

template <tree_indexer Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(Indexer&& indexer) noexcept
  : searcher_{std::move(indexer)} {}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::n_samples() const -> std::size_t {
    return searcher_.n_samples();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::n_features() const -> std::size_t {
    return searcher_.n_features();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::samples() const -> const SamplesViewType& {
    return searcher_.samples();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::root() const -> NodePtr {
    return searcher_.root();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::indexer() const -> const IndexerType& {
    return searcher_.indexer();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::features(const std::size_t sample_index) const {
    return searcher_.features(sample_index);
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::samples_in_tree_order() const -> IndicesSpanType {
    return searcher_.samples_in_tree_order();
}

template <tree_indexer Indexer>
template <search_buffer Buffer>
auto SingleTreeTraverser<Indexer>::operator()(Buffer&& buffer) const {
    return searcher_(std::forward<Buffer>(buffer));
}

template <tree_indexer Indexer>
template <search_buffer_batch Batch>
auto SingleTreeTraverser<Indexer>::operator()(Batch&& buffer_batch) const {
    return searcher_(std::forward<Batch>(buffer_batch));
}

// ---------------------------------------------------------------------------------------------------------------
// Dual-tree
// ---------------------------------------------------------------------------------------------------------------

template <tree_indexer Indexer>
DualTreeTraverser<Indexer>::DualTreeTraverser(const Indexer& indexer)
  : searcher_{indexer} {}

template <tree_indexer Indexer>
DualTreeTraverser<Indexer>::DualTreeTraverser(Indexer&& indexer) noexcept
  : searcher_{std::move(indexer)} {}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::n_samples() const -> std::size_t {
    return searcher_.n_samples();
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::n_features() const -> std::size_t {
    return searcher_.n_features();
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::samples() const -> const SamplesViewType& {
    return searcher_.samples();
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::root() const -> NodePtr {
    return searcher_.root();
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::indexer() const -> const IndexerType& {
    return searcher_.indexer();
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::features(const std::size_t sample_index) const {
    return searcher_.features(sample_index);
}

template <tree_indexer Indexer>
auto DualTreeTraverser<Indexer>::samples_in_tree_order() const -> IndicesSpanType {
    return searcher_.samples_in_tree_order();
}

template <tree_indexer Indexer>
template <search_buffer Buffer>
auto DualTreeTraverser<Indexer>::operator()(Buffer&& buffer) const {
    return searcher_(std::forward<Buffer>(buffer));
}

template <tree_indexer Indexer>
template <search_buffer_batch Batch>
auto DualTreeTraverser<Indexer>::operator()(Batch&& buffer_batch) const {
    return searcher_(std::forward<Batch>(buffer_batch));
}

template <tree_indexer Indexer>
template <typename QueryIndexer>
auto DualTreeTraverser<Indexer>::dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                                                   const datastruct::UnionFind<IndexType>& union_find_const_ref,
                                                   const DataType* squared_core_distances_ptr) const {
    return searcher_.dtt_shortest_edge(query_indexer, union_find_const_ref, squared_core_distances_ptr);
}

template <tree_indexer Indexer>
template <typename EdgesBuffer>
void DualTreeTraverser<Indexer>::dtt_shortest_edge(const std::vector<NodePtr>& query_nodes,
                                                   EdgesBuffer&                edge_buffer) const {
    searcher_.dtt_shortest_edge(query_nodes, edge_buffer);
}

}  // namespace ffcl::search
