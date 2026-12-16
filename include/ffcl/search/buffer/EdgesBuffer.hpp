#pragma once

// Edge buffer of the dual-tree Boruvka traversal.
//
// This is the hot path of HDBSCAN*, so it is not polymorphic: everything lives in flat arrays indexed by
// sample index, component representative or dense node id. The generic `StaticBuffer` strategies remain
// available for the kNN / radius queries of `SingleTreeTraverser::operator()`, which is where a client selects a buffer
// strategy.
//
// All distances handled here are **squared** mutual reachability distances. The caller squares the core
// distances once and takes the square root of the resulting spanning-tree edges once.
//
// One buffer belongs to one thread and lives for the whole MST. `prepare()` starts a Boruvka step: it
// resolves the components, clears the candidates of the previous step and seeds the buffer. Everything
// else in the buffer is either fixed for the whole MST (the node minimum core distances) or rebuilt from
// the candidates by `prepare()` (the node bounds).

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/bounds/distances/MinDistance.hpp"
#include "ffcl/datastruct/graph/spanning_tree/ComponentShortestEdges.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"  // for ffcl::datastruct::mst::Edge

#include "ffcl/datastruct/UnionFind.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

namespace ffcl::search::buffer {

template <typename QueryIndexer, typename ReferenceIndexer>
class EdgesBuffer {
  public:
    using IndexType    = std::common_type_t<typename QueryIndexer::IndexType, typename ReferenceIndexer::IndexType>;
    using DistanceType = std::common_type_t<typename QueryIndexer::DataType, typename ReferenceIndexer::DataType>;

    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(std::is_trivial_v<DistanceType>, "DistanceType must be trivial.");

    using QueryNodePtr     = typename QueryIndexer::NodePtr;
    using ReferenceNodePtr = typename ReferenceIndexer::NodePtr;

    using EdgeType = datastruct::mst::Edge<IndexType, DistanceType>;

    // `squared_core_distances` is indexed by sample and holds the squared core distances. The union-find
    // and the core distances must outlive the buffer, which is the whole MST.
    EdgesBuffer(const QueryIndexer&                     query_indexer,
                const ReferenceIndexer&                 reference_indexer,
                const datastruct::UnionFind<IndexType>& union_find_const_ref,
                const DistanceType*                     squared_core_distances);

    // Start a Boruvka step: resolve every sample's component, drop the candidates of the previous step,
    // seed the buffer and rebuild the node bounds. Each thread calls this on its own buffer inside the
    // parallel region, because the seeding walks the whole dataset.
    void prepare();

    // Shortest outgoing edge of every component that found one (squared mutual reachability weights),
    // indexed by component representative.
    auto component_to_shortest_edge() const -> std::vector<EdgeType>;

    // The components that hold a candidate, and the candidate itself. This is what the parallel step
    // reduces through a flat array.
    auto components_with_edge() const -> const std::vector<IndexType>&;

    auto component_best_edge(IndexType component) const -> const EdgeType&;

    template <typename... BufferArgs>
    void base_case(const QueryNodePtr& query_node, const ReferenceNodePtr& reference_node, BufferArgs&&...);

    // The base case with the feature count fixed, so that the distance function is chosen once per leaf
    // pair rather than once per pair of samples.
    template <std::size_t NFeatures>
    void base_case_n(const QueryNodePtr& query_node, const ReferenceNodePtr& reference_node);

    auto cost(const QueryNodePtr& query_node, const ReferenceNodePtr& reference_node) -> std::optional<DistanceType>;

    auto update_cost(const QueryNodePtr& query_node, const ReferenceNodePtr& reference_node, const DistanceType& cost)
        -> std::optional<DistanceType>;

  private:
    // Squared distances are always finite and non-negative, so the sentinel is the squared infinity.
    static constexpr auto kInfinitySquared = common::infinity<DistanceType>();

    // The indexer containing the queries but that could also contain reference indices.
    const QueryIndexer& query_indexer_const_ref_;
    // The indexer containing the references but that could also contain query indices.
    const ReferenceIndexer& reference_indexer_const_ref_;
    // Data structure that tells which samples already belong to the same component.
    const datastruct::UnionFind<IndexType>& union_find_const_ref_;
    // Squared core distances, indexed by sample.
    const DistanceType* squared_core_distances_ptr_;

    // Union-find representatives, resolved once per step because the union-find is fixed for a whole
    // Boruvka step.
    std::vector<IndexType> representative_vec_;

    // Shortest outgoing edge found so far for every component, indexed by the component representative.
    // The candidate is kept per component rather than per sample: a node's bound is then the maximum over
    // the distinct components it contains, which is tighter than the maximum over its samples and keeps
    // pruning effective once the components grow.
    std::vector<EdgeType>  component_best_edge_vec_;
    std::vector<char>      component_has_edge_vec_;
    std::vector<IndexType> components_with_edge_vec_;

    // Maximum of the component candidates over the subtree of every node. It is the bound used to prune a
    // node combination and it is maintained incrementally: after a base case the leaf is recomputed and
    // the value is propagated up the parent chain (O(depth)) instead of being recomputed on every
    // `cost()` call.
    std::vector<DistanceType> node_max_bound_vec_;

    // Component membership of every node: the representative shared by all of its samples, or nullopt.
    // The cache is invalidated by `prepare()` because the components change between steps.
    std::vector<char>      node_component_is_known_vec_;
    std::vector<char>      node_component_is_homogeneous_vec_;
    std::vector<IndexType> node_component_vec_;
    // Smallest squared core distance of the subtree of every node. The core distances do not change, so
    // this cache survives every step.
    std::vector<char>         node_min_squared_core_is_known_vec_;
    std::vector<DistanceType> node_min_squared_core_vec_;

    void resolve_representatives();

    void clear_candidates();

    auto compute_node_component_membership(const QueryNodePtr& node) -> std::optional<IndexType>;

    auto node_min_squared_core_distance(const QueryNodePtr& node) -> DistanceType;

    void refresh_node_max_bound(const QueryNodePtr& leaf_node);

    // Keep `edge` as the candidate of `component` if it is lighter than the one already stored.
    void offer_to_component(IndexType component, const EdgeType& edge);

    // Offer one real edge to both of its endpoint components, oriented so that the stored edge starts at
    // a sample of the component it is stored for.
    void offer_edge(IndexType sample_index_1, IndexType sample_index_2, DistanceType squared_weight);

    // The worst candidate over the components of a leaf: the largest stored edge weight, or the squared
    // infinity for a component without a candidate.
    auto leaf_max_bound(const QueryNodePtr& leaf_node) const -> DistanceType;

    // Walk the samples once in tree order and offer every adjacent cross-component pair as a real edge.
    void seed();

    // Recompute every node's bound from the current candidates, children before parents.
    void initialise_node_bounds_bottom_up();

    void collect_nodes_preorder(const QueryNodePtr& node, std::vector<QueryNodePtr>& nodes) const;
};

template <typename QueryIndexer, typename ReferenceIndexer>
auto make_edge_buffer(const QueryIndexer&                                            query_indexer,
                      const ReferenceIndexer&                                        reference_indexer,
                      const datastruct::UnionFind<typename QueryIndexer::IndexType>& union_find_const_ref,
                      const typename QueryIndexer::DataType*                         squared_core_distances)
    -> EdgesBuffer<QueryIndexer, ReferenceIndexer> {
    return EdgesBuffer<QueryIndexer, ReferenceIndexer>(query_indexer,
                                                       reference_indexer,
                                                       union_find_const_ref,
                                                       squared_core_distances);
}

template <typename QueryIndexer, typename ReferenceIndexer>
EdgesBuffer<QueryIndexer, ReferenceIndexer>::EdgesBuffer(const QueryIndexer&                     query_indexer,
                                                         const ReferenceIndexer&                 reference_indexer,
                                                         const datastruct::UnionFind<IndexType>& union_find_const_ref,
                                                         const DistanceType*                     squared_core_distances)
  : query_indexer_const_ref_{query_indexer}
  , reference_indexer_const_ref_{reference_indexer}
  , union_find_const_ref_{union_find_const_ref}
  , squared_core_distances_ptr_{squared_core_distances}
  , representative_vec_(query_indexer.n_samples())
  , component_best_edge_vec_(query_indexer.n_samples(), datastruct::mst::make_infinity_edge<IndexType, DistanceType>())
  , component_has_edge_vec_(query_indexer.n_samples(), 0)
  , components_with_edge_vec_{}
  , node_max_bound_vec_(query_indexer.n_nodes(), kInfinitySquared)
  , node_component_is_known_vec_(query_indexer.n_nodes(), 0)
  , node_component_is_homogeneous_vec_(query_indexer.n_nodes(), 0)
  , node_component_vec_(query_indexer.n_nodes(), 0)
  , node_min_squared_core_is_known_vec_(query_indexer.n_nodes(), 0)
  , node_min_squared_core_vec_(query_indexer.n_nodes(), kInfinitySquared) {
    resolve_representatives();
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::resolve_representatives() {
    for (std::size_t index = 0; index < representative_vec_.size(); ++index) {
        representative_vec_[index] = union_find_const_ref_.find_without_compression(static_cast<IndexType>(index));
    }
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::clear_candidates() {
    for (const auto& component : components_with_edge_vec_) {
        component_best_edge_vec_[component] = datastruct::mst::make_infinity_edge<IndexType, DistanceType>();
        component_has_edge_vec_[component]  = 0;
    }
    components_with_edge_vec_.clear();
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::prepare() {
    clear_candidates();
    resolve_representatives();
    // the components changed, so the cached membership of every node is stale
    std::fill(node_component_is_known_vec_.begin(), node_component_is_known_vec_.end(), 0);

    seed();
    initialise_node_bounds_bottom_up();
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::components_with_edge() const -> const std::vector<IndexType>& {
    return components_with_edge_vec_;
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::component_best_edge(IndexType component) const -> const EdgeType& {
    return component_best_edge_vec_[component];
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::component_to_shortest_edge() const -> std::vector<EdgeType> {
    auto edges = std::vector<EdgeType>{};
    edges.reserve(components_with_edge_vec_.size());

    for (const auto& component : components_with_edge_vec_) {
        edges.emplace_back(component_best_edge_vec_[component]);
    }
    return edges;
}

template <typename QueryIndexer, typename ReferenceIndexer>
template <typename... BufferArgs>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::base_case(const QueryNodePtr&     query_node,
                                                            const ReferenceNodePtr& reference_node,
                                                            BufferArgs&&...) {
    // The feature count is fixed for the whole leaf pair, so the distance function is chosen once here
    // instead of once per pair of samples.
    switch (reference_indexer_const_ref_.n_features()) {
    case 1:
        return base_case_n<1>(query_node, reference_node);
    case 2:
        return base_case_n<2>(query_node, reference_node);
    case 3:
        return base_case_n<3>(query_node, reference_node);
    case 4:
        return base_case_n<4>(query_node, reference_node);
    default:
        break;
    }
    base_case_n<0>(query_node, reference_node);
}

template <typename QueryIndexer, typename ReferenceIndexer>
template <std::size_t NFeatures>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::base_case_n(const QueryNodePtr&     query_node,
                                                              const ReferenceNodePtr& reference_node) {
    // Component membership of the whole reference node: when every reference sample belongs to the same
    // component, a query sample from that component has nothing to find here.
    const auto optional_reference_component = compute_node_component_membership(reference_node);
    const auto reference_min_squared_core   = node_min_squared_core_distance(reference_node);

    const auto reference_range_first = reference_node->indices_range_.first();
    const auto reference_range_last  = reference_node->indices_range_.last();

    const auto n_features = reference_indexer_const_ref_.n_features();
    for (auto query_it = query_node->indices_range_.first(); query_it != query_node->indices_range_.last();
         ++query_it) {
        const auto query_index     = static_cast<IndexType>(*query_it);
        const auto query_component = representative_vec_[query_index];

        if (optional_reference_component && *optional_reference_component == query_component) {
            continue;
        }
        const auto query_squared_core = squared_core_distances_ptr_[static_cast<std::size_t>(query_index)];

        // Point-to-node prune: the smallest squared mutual reachability distance between this sample and any
        // sample of the reference node. If it cannot beat the component's current candidate the node is
        // skipped.
        if (component_has_edge_vec_[query_component]) {
            auto squared_lower_bound = datastruct::bounds::squared_min_distance(
                query_indexer_const_ref_.begin() + static_cast<std::ptrdiff_t>(query_index) * n_features,
                query_indexer_const_ref_.begin() + static_cast<std::ptrdiff_t>(query_index + 1) * n_features,
                reference_node->bound_);

            squared_lower_bound = common::math::heuristics::mutual_reachability_distance(squared_lower_bound,
                                                                                         query_squared_core,
                                                                                         reference_min_squared_core);

            if (squared_lower_bound >= std::get<2>(component_best_edge_vec_[query_component])) {
                continue;
            }
        }
        const auto query_first =
            query_indexer_const_ref_.begin() + static_cast<std::ptrdiff_t>(query_index) * n_features;

        for (auto reference_it = reference_range_first; reference_it != reference_range_last; ++reference_it) {
            const auto reference_index = static_cast<IndexType>(*reference_it);

            if (query_component == representative_vec_[reference_index]) {
                continue;
            }
            const auto reference_squared_core = squared_core_distances_ptr_[static_cast<std::size_t>(reference_index)];

            // Cheap per-candidate prune: if the reference sample's own core distance already exceeds the
            // component's current candidate there is nothing to gain.
            if (component_has_edge_vec_[query_component] &&
                reference_squared_core >= std::get<2>(component_best_edge_vec_[query_component])) {
                continue;
            }
            const auto reference_first =
                reference_indexer_const_ref_.begin() + static_cast<std::ptrdiff_t>(reference_index) * n_features;

            const auto squared_distance = common::math::heuristics::squared_euclidean_distance_n<NFeatures>(
                query_first,
                query_first + static_cast<std::ptrdiff_t>(n_features),
                reference_first,
                reference_first + static_cast<std::ptrdiff_t>(n_features));

            const auto squared_mutual_reachability =
                common::math::heuristics::mutual_reachability_distance(squared_distance,
                                                                       query_squared_core,
                                                                       reference_squared_core);

            offer_to_component(
                query_component,
                ffcl::datastruct::mst::make_edge(query_index, reference_index, squared_mutual_reachability));
        }
    }
    refresh_node_max_bound(query_node);
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::leaf_max_bound(const QueryNodePtr& leaf_node) const -> DistanceType {
    auto max_bound = DistanceType{};

    for (auto index_it = leaf_node->indices_range_.first(); index_it != leaf_node->indices_range_.last(); ++index_it) {
        const auto component = representative_vec_[static_cast<IndexType>(*index_it)];

        // a component without a candidate still needs an infinite distance, so it must not lower the bound
        max_bound = std::max(
            max_bound,
            component_has_edge_vec_[component] ? std::get<2>(component_best_edge_vec_[component]) : kInfinitySquared);
    }
    return max_bound;
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::refresh_node_max_bound(const QueryNodePtr& leaf_node) {
    const auto max_bound = leaf_max_bound(leaf_node);

    if (max_bound >= node_max_bound_vec_[leaf_node->node_id()]) {
        return;
    }
    node_max_bound_vec_[leaf_node->node_id()] = max_bound;

    // Propagate upwards while the parent's bound actually improves.
    auto parent_node = leaf_node->parent_;

    while (parent_node) {
        const auto parent_id = parent_node->node_id();
        const auto new_bound = std::max(node_max_bound_vec_[parent_node->left_->node_id()],
                                        node_max_bound_vec_[parent_node->right_->node_id()]);

        if (new_bound >= node_max_bound_vec_[parent_id]) {
            break;
        }
        node_max_bound_vec_[parent_id] = new_bound;
        parent_node                    = parent_node->parent_;
    }
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::compute_node_component_membership(const QueryNodePtr& node)
    -> std::optional<IndexType> {
    const auto node_id = node->node_id();

    if (node_component_is_known_vec_[node_id]) {
        return node_component_is_homogeneous_vec_[node_id] ? std::make_optional(node_component_vec_[node_id])
                                                           : std::optional<IndexType>{std::nullopt};
    }
    auto optional_component = std::optional<IndexType>{std::nullopt};
    bool is_first_sample    = true;
    bool is_consistent      = true;

    const auto consider_sample = [&](const IndexType& sample_index) {
        const auto sample_component = representative_vec_[sample_index];

        if (is_first_sample) {
            optional_component = sample_component;
            is_first_sample    = false;

        } else if (!optional_component || *optional_component != sample_component) {
            optional_component = std::nullopt;
            is_consistent      = false;
        }
    };

    for (auto index_it = node->indices_range_.first(); index_it != node->indices_range_.last(); ++index_it) {
        consider_sample(static_cast<IndexType>(*index_it));

        if (!is_consistent) {
            break;
        }
    }
    if (is_consistent && !node->is_leaf()) {
        for (const auto& child_node : {node->left_, node->right_}) {
            const auto optional_child_component = compute_node_component_membership(child_node);

            if (!optional_child_component || (optional_component && *optional_component != *optional_child_component)) {
                optional_component = std::nullopt;
                is_consistent      = false;
                break;
            }
            if (!optional_component) {
                optional_component = optional_child_component;
            }
        }
    }
    node_component_is_known_vec_[node_id]       = 1;
    node_component_is_homogeneous_vec_[node_id] = optional_component.has_value() ? 1 : 0;
    node_component_vec_[node_id]                = optional_component.value_or(0);

    return optional_component;
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::node_min_squared_core_distance(const QueryNodePtr& node)
    -> DistanceType {
    const auto node_id = node->node_id();

    if (node_min_squared_core_is_known_vec_[node_id]) {
        return node_min_squared_core_vec_[node_id];
    }
    auto min_squared_core = kInfinitySquared;

    for (auto index_it = node->indices_range_.first(); index_it != node->indices_range_.last(); ++index_it) {
        min_squared_core = std::min(min_squared_core, squared_core_distances_ptr_[static_cast<std::size_t>(*index_it)]);
    }
    if (!node->is_leaf()) {
        min_squared_core = std::min(min_squared_core, node_min_squared_core_distance(node->left_));
        min_squared_core = std::min(min_squared_core, node_min_squared_core_distance(node->right_));
    }
    node_min_squared_core_vec_[node_id]          = min_squared_core;
    node_min_squared_core_is_known_vec_[node_id] = 1;

    return min_squared_core;
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::cost(const QueryNodePtr&     query_node,
                                                       const ReferenceNodePtr& reference_node)
    -> std::optional<DistanceType> {
    // Component prune: nothing to find when both nodes are entirely inside the same component.
    const auto optional_query_component     = compute_node_component_membership(query_node);
    const auto optional_reference_component = compute_node_component_membership(reference_node);

    if (optional_query_component && optional_query_component == optional_reference_component) {
        return std::nullopt;
    }
    // Bound prune: the smallest possible squared mutual reachability distance between the two nodes.
    auto squared_min_distance = datastruct::bounds::squared_min_distance(query_node->bound_, reference_node->bound_);

    const auto min_squared_core =
        std::max(node_min_squared_core_distance(query_node), node_min_squared_core_distance(reference_node));

    squared_min_distance = common::math::heuristics::mutual_reachability_distance(squared_min_distance,
                                                                                  min_squared_core,
                                                                                  min_squared_core);

    return node_max_bound_vec_[query_node->node_id()] <= squared_min_distance
               ? std::nullopt
               : std::make_optional(squared_min_distance);
}

template <typename QueryIndexer, typename ReferenceIndexer>
auto EdgesBuffer<QueryIndexer, ReferenceIndexer>::update_cost(const QueryNodePtr& query_node,
                                                              const ReferenceNodePtr&,
                                                              const DistanceType& cost) -> std::optional<DistanceType> {
    return node_max_bound_vec_[query_node->node_id()] <= cost ? std::nullopt : std::make_optional(cost);
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::offer_to_component(const IndexType component, const EdgeType& edge) {
    // An infinite or NaN weight never beats the infinity sentinel and must not list the component either: the
    // sentinel's endpoints are not samples, and the callers index arrays with them.
    if (!(std::get<2>(edge) < std::get<2>(component_best_edge_vec_[component]))) {
        return;
    }
    if (!component_has_edge_vec_[component]) {
        component_has_edge_vec_[component] = 1;
        components_with_edge_vec_.emplace_back(component);
    }
    component_best_edge_vec_[component] = edge;
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::offer_edge(IndexType    sample_index_1,
                                                             IndexType    sample_index_2,
                                                             DistanceType squared_weight) {
    const auto component_1 = representative_vec_[sample_index_1];
    const auto component_2 = representative_vec_[sample_index_2];

    // oriented so that each stored edge starts at a sample of the component it is stored for
    offer_to_component(component_1, ffcl::datastruct::mst::make_edge(sample_index_1, sample_index_2, squared_weight));
    offer_to_component(component_2, ffcl::datastruct::mst::make_edge(sample_index_2, sample_index_1, squared_weight));
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::collect_nodes_preorder(const QueryNodePtr&        node,
                                                                         std::vector<QueryNodePtr>& nodes) const {
    nodes[node->node_id()] = node;

    if (!node->is_leaf()) {
        collect_nodes_preorder(node->left_, nodes);
        collect_nodes_preorder(node->right_, nodes);
    }
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::initialise_node_bounds_bottom_up() {
    auto nodes = std::vector<QueryNodePtr>(query_indexer_const_ref_.n_nodes(), nullptr);

    if (const auto root = query_indexer_const_ref_.root()) {
        collect_nodes_preorder(root, nodes);
    }
    // Node ids are pre-order, so walking them backwards visits every child before its parent.
    for (std::size_t node_index = nodes.size(); node_index-- > 0;) {
        const auto& node = nodes[node_index];

        if (!node) {
            continue;
        }
        auto bound = DistanceType{};

        if (node->is_leaf()) {
            bound = leaf_max_bound(node);
        } else {
            bound = std::max(node_max_bound_vec_[node->left_->node_id()], node_max_bound_vec_[node->right_->node_id()]);
        }
        node_max_bound_vec_[node->node_id()] = bound;
    }
}

template <typename QueryIndexer, typename ReferenceIndexer>
void EdgesBuffer<QueryIndexer, ReferenceIndexer>::seed() {
    const auto root = query_indexer_const_ref_.root();

    if (!root) {
        return;
    }
    // Internal nodes own no samples, so the root's own range is empty. The sample range in tree order runs
    // from the leftmost leaf's first index to the rightmost leaf's last one; when the leaves are not one
    // contiguous block there is no such order and the seeding is skipped, which is the safe choice.
    const auto index_range = query_indexer_const_ref_.samples_in_tree_order();

    if (index_range.empty()) {
        return;
    }
    const auto n_features = query_indexer_const_ref_.n_features();
    const auto samples    = query_indexer_const_ref_.begin();

    auto previous_index = std::optional<IndexType>{};

    for (auto index_it = index_range.begin(); index_it != index_range.end(); ++index_it) {
        const auto sample_index = static_cast<IndexType>(*index_it);

        if (previous_index) {
            const auto previous_component = representative_vec_[*previous_index];
            const auto component          = representative_vec_[sample_index];

            if (previous_component != component) {
                const auto squared_distance = common::math::heuristics::squared_euclidean_distance(
                    samples + static_cast<std::ptrdiff_t>(*previous_index) * n_features,
                    samples + static_cast<std::ptrdiff_t>(*previous_index + 1) * n_features,
                    samples + static_cast<std::ptrdiff_t>(sample_index) * n_features,
                    samples + static_cast<std::ptrdiff_t>(sample_index + 1) * n_features);

                const auto squared_mutual_reachability = common::math::heuristics::mutual_reachability_distance(
                    squared_distance,
                    squared_core_distances_ptr_[static_cast<std::size_t>(*previous_index)],
                    squared_core_distances_ptr_[static_cast<std::size_t>(sample_index)]);

                offer_edge(*previous_index, sample_index, squared_mutual_reachability);
            }
        }
        previous_index = sample_index;
    }
}

}  // namespace ffcl::search::buffer
