#pragma once

// The traversal strategies over a reference tree, as types.
//
// A traverser is what an algorithm takes when it needs to search a tree. The strategy is a template argument,
// so switching it costs nothing at run time and does not change the rest of the call site:
//
//     DualTreeTraverser<Indexer>    single-tree queries and the dual-tree shortest-edge step (the default)
//     SingleTreeTraverser<Indexer>  single-tree queries only
//
// This header carries the traits the strategies satisfy and pulls in both. Include
// `SingleTreeTraverser.hpp` or `DualTreeTraverser.hpp` directly to get only the one you need.
//
// C++17 has no concepts, so the `traverser` requirement is a `void_t` detection trait plus a `static_assert`
// at the entry point, the same way `is_tree_index_v` and `is_knn_index_v` spell the C++23 capabilities.

#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/UnionFind.hpp"

#include "ffcl/search/DualTreeTraverser.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"

#include <cstddef>
#include <type_traits>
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

}  // namespace ffcl::search
