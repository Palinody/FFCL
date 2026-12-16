#pragma once

// The dual-tree traversal strategy over a reference tree.
//
// `DualTreeTraverser` answers the same buffer queries as `SingleTreeTraverser`, which it derives from, and adds
// the shortest-edge step: a query subtree is descended against the reference subtree, pruned on both sides.
// That step is what makes the dual-tree Boruvka pass fast, and it is why HDBSCAN defaults to this strategy.
//
// `BoruvkasAlgorithm` takes the traverser alone and reads its `IndexerType`, so a template below this one
// carries a single parameter.

#include "ffcl/common/math/Infinity.hpp"

#include "ffcl/datastruct/UnionFind.hpp"

#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/EdgesBuffer.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::search {

// Which side of a node combination one descent splits.
enum class DescendSide { query, reference };

template <typename Indexer>
class DualTreeTraverser : public SingleTreeTraverser<Indexer> {
  public:
    using IndexerType = Indexer;
    using IndexType   = typename Indexer::IndexType;
    using DataType    = typename Indexer::DataType;
    using NodePtr     = typename Indexer::NodePtr;

    using SingleTreeTraverser<Indexer>::SingleTreeTraverser;

    // The shortest edge of every component, from a query tree to the reference tree this traverser owns. Throws
    // `std::invalid_argument` when the two trees do not have the same feature count.
    template <typename QueryIndexer>
    auto dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                           const datastruct::UnionFind<IndexType>& union_find_const_ref,
                           const DataType*                         squared_core_distances_ptr) const;

    // The same step restricted to a caller-provided set of query nodes and writing into a caller-provided
    // buffer. This is what lets the Boruvka step be parallelised over disjoint query subtrees: each thread
    // owns its buffer, so no state is shared. The buffer must already be prepared for the current step
    // (`EdgesBuffer::prepare`), which each thread does once inside the parallel region.
    template <typename EdgesBuffer>
    void dtt_shortest_edge(const std::vector<NodePtr>& query_nodes, EdgesBuffer& edge_buffer) const;

  private:
    template <typename QueryNodePtr, typename EdgesBuffer, typename... BufferArgs>
    void dual_tree_traversal_with_core_distances(const QueryNodePtr&     query_node,
                                                 const NodePtr&          reference_node,
                                                 EdgesBuffer&            edge_buffer,
                                                 std::optional<DataType> optional_cost,
                                                 bool                    bypass_cost_calculation,
                                                 BufferArgs&&... buffer_args) const;

    template <DescendSide Side, typename QueryNodePtr, typename EdgesBuffer, typename... BufferArgs>
    void descend_children(const QueryNodePtr& query_node,
                          const NodePtr&      reference_node,
                          EdgesBuffer&        edge_buffer,
                          BufferArgs&&... buffer_args) const;
};

template <typename Indexer>
DualTreeTraverser(Indexer) -> DualTreeTraverser<Indexer>;

template <typename Indexer>
template <typename QueryIndexer>
auto DualTreeTraverser<Indexer>::dtt_shortest_edge(const QueryIndexer&                     query_indexer,
                                                   const datastruct::UnionFind<IndexType>& union_find_const_ref,
                                                   const DataType* squared_core_distances_ptr) const {
    if (query_indexer.n_features() != this->indexer().n_features()) {
        throw std::invalid_argument("FFCL: the query tree has " + std::to_string(query_indexer.n_features()) +
                                    " features, the reference tree " + std::to_string(this->indexer().n_features()) +
                                    ". A dual-tree query pairs samples with the same feature count.");
    }
    auto edge_buffer =
        buffer::make_edge_buffer(query_indexer, this->indexer(), union_find_const_ref, squared_core_distances_ptr);

    edge_buffer.prepare();

    dual_tree_traversal_with_core_distances(query_indexer.root(),
                                            this->indexer().root(),
                                            edge_buffer,
                                            std::nullopt,
                                            false);

    return edge_buffer.component_to_shortest_edge();
}

template <typename Indexer>
template <typename EdgesBuffer>
void DualTreeTraverser<Indexer>::dtt_shortest_edge(const std::vector<NodePtr>& query_nodes,
                                                   EdgesBuffer&                edge_buffer) const {
    for (const auto& query_node : query_nodes) {
        dual_tree_traversal_with_core_distances(query_node, this->indexer().root(), edge_buffer, std::nullopt, false);
    }
}

template <typename Indexer>
template <typename QueryNodePtr, typename EdgesBuffer, typename... BufferArgs>
void DualTreeTraverser<Indexer>::dual_tree_traversal_with_core_distances(const QueryNodePtr&     query_node,
                                                                         const NodePtr&          reference_node,
                                                                         EdgesBuffer&            edge_buffer,
                                                                         std::optional<DataType> optional_cost,
                                                                         bool bypass_cost_calculation,
                                                                         BufferArgs&&... buffer_args) const {
    // Calculate or update the cost if necessary. The caller already scored the combination when it built its
    // priority queue, in which case `bypass_cost_calculation` is set and the score is reused.
    if (!bypass_cost_calculation) {
        optional_cost = optional_cost ? edge_buffer.update_cost(query_node, reference_node, *optional_cost)
                                      : edge_buffer.cost(query_node, reference_node);

        if (!optional_cost) {
            return;
        }
    }
    // Base case: only leaf/leaf combinations are brute forced. The leaves of the KDTree cover every sample
    // exactly once (an internal node owns no sample, its pivot is stored at the end of its left child range),
    // so the leaf/leaf base cases alone are a complete enumeration of the point pairs.
    if (query_node->is_leaf() && reference_node->is_leaf()) {
        edge_buffer.base_case(query_node, reference_node, std::forward<BufferArgs>(buffer_args)...);
        return;
    }
    // Descend a single side per call, always the larger one. This is the size balanced descent of the
    // reference dual-tree Boruvka implementations: it reaches every leaf/leaf combination exactly once, so no
    // visited-combination bookkeeping is needed and the recursion depth stays logarithmic.
    if (query_node->is_leaf() || (!reference_node->is_leaf() && reference_node->diameter() > query_node->diameter())) {
        descend_children<DescendSide::reference>(query_node,
                                                 reference_node,
                                                 edge_buffer,
                                                 std::forward<BufferArgs>(buffer_args)...);

    } else {
        descend_children<DescendSide::query>(query_node,
                                             reference_node,
                                             edge_buffer,
                                             std::forward<BufferArgs>(buffer_args)...);
    }
}

template <typename Indexer>
template <DescendSide Side, typename QueryNodePtr, typename EdgesBuffer, typename... BufferArgs>
void DualTreeTraverser<Indexer>::descend_children(const QueryNodePtr& query_node,
                                                  const NodePtr&      reference_node,
                                                  EdgesBuffer&        edge_buffer,
                                                  BufferArgs&&... buffer_args) const {
    // The node that is split on this side, and the child type that follows from it.
    const auto& split_node = [&]() -> const auto& {
        if constexpr (Side == DescendSide::query) {
            return query_node;
        } else {
            return reference_node;
        }
    }();

    // Fixed two-element ordering: a std::priority_queue here would heap-allocate once per node combination,
    // which dominates at large sample counts.
    using ChildNodePtr = std::decay_t<decltype(split_node->left_)>;

    auto children = std::array<std::tuple<ChildNodePtr, DataType>, 2>{};

    for (std::size_t child_index = 0; child_index < 2; ++child_index) {
        const auto& child_node = (child_index == 0) ? split_node->left_ : split_node->right_;

        const auto child_cost =
            [&] {
                if constexpr (Side == DescendSide::query) {
                    return edge_buffer.cost(child_node, reference_node);
                } else {
                    return edge_buffer.cost(query_node, child_node);
                }
            }()
                .value_or(common::infinity<DataType>());

        children[child_index] = std::make_tuple(child_node, child_cost);
    }
    if (std::get<1>(children[1]) < std::get<1>(children[0])) {
        std::swap(children[0], children[1]);
    }
    // The closest child is descended first so that the other side is scored against tightened buffers as
    // early as possible; the second one is re-scored because the first descent may have made it prunable.
    for (std::size_t child_index = 0; child_index < 2; ++child_index) {
        const auto& [child_node, child_cost] = children[child_index];

        if (child_cost >= common::infinity<DataType>()) {
            continue;
        }
        auto optional_cost = child_index == 0 ? std::optional<DataType>{} : std::optional<DataType>{child_cost};

        if constexpr (Side == DescendSide::query) {
            dual_tree_traversal_with_core_distances(child_node,
                                                    reference_node,
                                                    edge_buffer,
                                                    optional_cost,
                                                    child_index == 0,
                                                    std::forward<BufferArgs>(buffer_args)...);
        } else {
            dual_tree_traversal_with_core_distances(query_node,
                                                    child_node,
                                                    edge_buffer,
                                                    optional_cost,
                                                    child_index == 0,
                                                    std::forward<BufferArgs>(buffer_args)...);
        }
    }
}

}  // namespace ffcl::search
