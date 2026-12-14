#pragma once

// The traversal strategies over a reference tree, as types.
//
// A traverser is what an algorithm takes when it needs to search a tree. The strategy is a template argument,
// so switching it costs nothing at run time and does not change the rest of the call site:
//
//     DualTreeTraverser<Indexer>    single-tree queries and the dual-tree shortest-edge step (the default)
//     SingleTreeTraverser<Indexer>  single-tree queries only
//
// This header carries the concepts the strategies satisfy and pulls in both. Include
// `SingleTreeTraverser.hpp` or `DualTreeTraverser.hpp` directly to get only the one you need.

#include "ffcl/search/DualTreeTraverser.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"

#include <concepts>
#include <cstddef>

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

}  // namespace ffcl::search
