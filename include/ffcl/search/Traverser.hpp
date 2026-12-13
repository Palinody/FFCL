#pragma once

// The traversal strategies over a reference tree, as types.
//
// A traverser is what an algorithm takes when it needs to search a tree: it holds the indexer, answers the
// single-tree buffer query, and, for the dual-tree strategy, the dual-tree Boruvka step. The strategy is a
// template argument, so switching it costs nothing at run time and does not change the rest of the call site:
//
//     DualTreeTraverser<Indexer>    single-tree queries and the dual-tree shortest-edge step (the default)
//     SingleTreeTraverser<Indexer>  single-tree queries only
//
// Both are thin fronts over `search::Searcher`, which owns the `TreeTraverser` and validates the queries.
//
// C++17 has no concepts, so the `traverser` requirement is a `void_t` detection trait plus a `static_assert`
// at the entry point, the same way `is_tree_index_v` and `is_knn_index_v` spell the C++23 capabilities.

#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/UnionFind.hpp"

#include "ffcl/search/Search.hpp"
#include "ffcl/search/TreeTraverser.hpp"
#include "ffcl/search/buffer/EdgesBuffer.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::search {

// What an algorithm needs from a traverser: the indexer's types, its accessors, and the buffer query. The
// indexer a traverser carries has to be a tree index, because that is the structure it descends; the
// requirement therefore sits on the traverser and not on the algorithm's indexer parameter.
template <typename T, typename = void>
struct is_traverser : std::false_type {};

template <typename T>
struct is_traverser<T,
                    std::void_t<typename T::IndexerType,
                                typename T::IndexType,
                                typename T::DataType,
                                typename T::NodePtr,
                                decltype(std::declval<const T&>().n_samples()),
                                decltype(std::declval<const T&>().n_features()),
                                decltype(std::declval<const T&>().root()),
                                decltype(std::declval<const T&>().indexer()),
                                decltype(std::declval<const T&>().features_range_first(std::size_t{})),
                                decltype(std::declval<const T&>().features_range_last(std::size_t{}))>>
  : std::bool_constant<common::is_tree_index_v<typename T::IndexerType>> {};

template <typename T>
inline constexpr bool is_traverser_v = is_traverser<T>::value;

// A traverser over exactly `Indexer`. The alias is a `bool_constant` so that it reads as a predicate:
// `traverser_of_t<Traverser, Indexer>::value`.
template <typename T, typename Indexer>
using traverser_of_t = std::bool_constant<is_traverser_v<T> && std::is_same_v<typename T::IndexerType, Indexer>>;

// The dual-tree strategy additionally answers the shortest outgoing edge of every component, in both the
// whole-tree form the sequential step uses and the per-subtree form the parallel step uses.
template <typename T, typename = void>
struct is_dual_traverser : std::false_type {};

template <typename T>
struct is_dual_traverser<
    T,
    std::void_t<decltype(std::declval<const T&>().dtt_shortest_edge(
                    std::declval<const typename T::IndexerType&>(),
                    std::declval<const datastruct::UnionFind<typename T::IndexType>&>(),
                    std::declval<const typename T::DataType*>())),
                decltype(std::declval<const T&>().dtt_shortest_edge(
                    std::declval<const std::vector<typename T::NodePtr>&>(),
                    std::declval<buffer::EdgesBuffer<typename T::IndexerType, typename T::IndexerType>&>()))>>
  : std::bool_constant<is_traverser_v<T>> {};

template <typename T>
inline constexpr bool is_dual_traverser_v = is_dual_traverser<T>::value;

// The single-tree strategy: one search at a time, descending the reference tree against the buffer's bound.
template <typename Indexer>
class SingleTreeTraverser {
  public:
    // The indexer this traverser carries. An algorithm templated on the traverser alone pulls the indexer,
    // and the types derived from it, out through this alias.
    using IndexerType = Indexer;

    static_assert(common::is_tree_index_v<Indexer>,
                  "SingleTreeTraverser: Indexer must be a tree index (IndexType, DataType, the iterator types, "
                  "NodePtr, n_samples(), n_features(), root() and features_range_first()/last())");

    using IndexType = typename Indexer::IndexType;
    using DataType  = typename Indexer::DataType;
    using NodePtr   = typename Indexer::NodePtr;

    static_assert(std::is_trivial_v<IndexType>, "SingleTreeTraverser: IndexType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "SingleTreeTraverser: DataType must be trivial.");

    explicit SingleTreeTraverser(const Indexer& indexer);

    explicit SingleTreeTraverser(Indexer&& indexer) noexcept;

    std::size_t n_samples() const;

    std::size_t n_features() const;

    auto root() const;

    auto indexer() const -> const IndexerType&;

    auto features_range_first(std::size_t sample_index) const;

    auto features_range_last(std::size_t sample_index) const;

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

  protected:
    Searcher<Indexer> searcher_;
};

// The dual-tree strategy: the same queries, plus the shortest-edge step that descends a query subtree against
// the reference subtree. It is a `SingleTreeTraverser` with one operation added, so it derives from it rather
// than repeating the accessors.
template <typename Indexer>
class DualTreeTraverser : public SingleTreeTraverser<Indexer> {
  public:
    using IndexerType = Indexer;
    using IndexType   = typename Indexer::IndexType;
    using DataType    = typename Indexer::DataType;
    using NodePtr     = typename Indexer::NodePtr;

    using SingleTreeTraverser<Indexer>::SingleTreeTraverser;

    template <typename QueryIndexer>
    auto dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                           const datastruct::UnionFind<IndexType>& union_find_const_ref,
                           const DataType*                         squared_core_distances_ptr) const;

    template <typename EdgesBuffer>
    void dtt_shortest_edge(const std::vector<NodePtr>& query_nodes, EdgesBuffer& edge_buffer) const;
};

template <typename Indexer>
SingleTreeTraverser(Indexer) -> SingleTreeTraverser<Indexer>;

template <typename Indexer>
DualTreeTraverser(Indexer) -> DualTreeTraverser<Indexer>;

// --- single tree ------------------------------------------------------------------------------------

template <typename Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(const Indexer& indexer)
  : searcher_{indexer} {}

template <typename Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(Indexer&& indexer) noexcept
  : searcher_{std::move(indexer)} {}

template <typename Indexer>
std::size_t SingleTreeTraverser<Indexer>::n_samples() const {
    return searcher_.n_samples();
}

template <typename Indexer>
std::size_t SingleTreeTraverser<Indexer>::n_features() const {
    return searcher_.n_features();
}

template <typename Indexer>
auto SingleTreeTraverser<Indexer>::root() const {
    return searcher_.root();
}

template <typename Indexer>
auto SingleTreeTraverser<Indexer>::indexer() const -> const IndexerType& {
    return searcher_.indexer();
}

template <typename Indexer>
auto SingleTreeTraverser<Indexer>::features_range_first(std::size_t sample_index) const {
    return searcher_.features_range_first(sample_index);
}

template <typename Indexer>
auto SingleTreeTraverser<Indexer>::features_range_last(std::size_t sample_index) const {
    return searcher_.features_range_last(sample_index);
}

template <typename Indexer>
template <typename ForwardedBuffer,
          typename std::enable_if_t<!common::is_iterable_v<ForwardedBuffer> &&
                                        common::is_crtp_of<ForwardedBuffer, buffer::StaticBuffer>::value,
                                    bool>>
ForwardedBuffer SingleTreeTraverser<Indexer>::operator()(ForwardedBuffer&& forwarded_buffer) const {
    return searcher_(std::forward<ForwardedBuffer>(forwarded_buffer));
}

template <typename Indexer>
template <typename ForwardedBufferBatch,
          typename std::
              enable_if_t<common::is_iterable_of_static_base<ForwardedBufferBatch, buffer::StaticBuffer>::value, bool>>
ForwardedBufferBatch SingleTreeTraverser<Indexer>::operator()(ForwardedBufferBatch&& forwarded_buffer_batch) const {
    return searcher_(std::forward<ForwardedBufferBatch>(forwarded_buffer_batch));
}

// --- dual tree --------------------------------------------------------------------------------------

template <typename Indexer>
template <typename QueryIndexer>
auto DualTreeTraverser<Indexer>::dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                                                   const datastruct::UnionFind<IndexType>& union_find_const_ref,
                                                   const DataType* squared_core_distances_ptr) const {
    return this->searcher_.dtt_shortest_edge(query_indexer, union_find_const_ref, squared_core_distances_ptr);
}

template <typename Indexer>
template <typename EdgesBuffer>
void DualTreeTraverser<Indexer>::dtt_shortest_edge(const std::vector<NodePtr>& query_nodes,
                                                   EdgesBuffer&                edge_buffer) const {
    this->searcher_.dtt_shortest_edge(query_nodes, edge_buffer);
}

}  // namespace ffcl::search
