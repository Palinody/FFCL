#pragma once

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Timer.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/graph/spanning_tree/ComponentShortestEdges.hpp"
#include "ffcl/datastruct/graph/spanning_tree/CoreDistances.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MSTBuilder.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"

#include "ffcl/search/buffer/EdgesBuffer.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"

#include "ffcl/search/Traverser.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl {

// `Traverser` is the traversal strategy and carries the indexer it traverses, so this takes one parameter:
// `BoruvkasAlgorithm<DualTreeTraverser<Indexer>>` for the dual-tree path,
// `BoruvkasAlgorithm<SingleTreeTraverser<Indexer>>` for the single-tree one. Which of `make_tree` and
// `make_tree_2` a caller can use follows from the traverser, not from a second template argument.
template <typename Traverser>
class BoruvkasAlgorithm {
  public:
    using TraverserType = Traverser;
    using Indexer       = typename Traverser::IndexerType;
    using IndexType     = typename Traverser::IndexType;
    using ValueType     = typename Traverser::DataType;

    static_assert(search::is_traverser_v<Traverser>,
                  "BoruvkasAlgorithm: Traverser must be a traversal strategy over a tree index, i.e. "
                  "search::SingleTreeTraverser<Indexer> or search::DualTreeTraverser<Indexer>.");
    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(std::is_trivial_v<ValueType>, "ValueType must be trivial.");

    using IndicesIteratorType = typename Indexer::IndicesIteratorType;
    using SamplesIteratorType = typename Indexer::SamplesIteratorType;

    static_assert(common::is_iterator<IndicesIteratorType>::value, "IndicesIteratorType is not an iterator");
    static_assert(common::is_iterator<SamplesIteratorType>::value, "SamplesIteratorType is not an iterator");

    using EdgeType = datastruct::mst::Edge<IndexType, ValueType>;

    using CoreDistancesArrayType = datastruct::mst::CoreDistancesArray<ValueType>;
    // The dual-tree pass works on squared distances and only takes the square root of the final edges.
    using SquaredCoreDistancesArrayType = datastruct::mst::CoreDistancesArray<ValueType>;

    using MSTBuilderType = MSTBuilder<IndexType, ValueType>;

    // Shortest outgoing edge of every component, reduced over the per-thread buffers of a step.
    using ComponentShortestEdgesType = datastruct::mst::ComponentShortestEdges<IndexType, ValueType>;

    struct Options {
        Options() = default;

        Options& k_nearest_neighbors(std::size_t k_nearest_neighbors) {
            k_nearest_neighbors_ = k_nearest_neighbors;
            return *this;
        }

        Options& parallel_execution(bool parallel_execution) {
            parallel_execution_ = parallel_execution;
            return *this;
        }

        std::size_t k_nearest_neighbors_ = 3;
        // Only meaningful when the library is compiled with `-DTHREADS_ENABLED=true`.
        bool parallel_execution_ =
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
            true;
#else
            false;
#endif
    };

    BoruvkasAlgorithm() = default;

    BoruvkasAlgorithm(const Options& options);

    BoruvkasAlgorithm(const BoruvkasAlgorithm&) = delete;

    BoruvkasAlgorithm<Traverser>& set_options(const Options& options);

    // The single-tree Boruvka path: one search per sample per step.
    //
    // Both paths span every sample of the dataset the tree was built on, so the tree must index all of them:
    // a tree over some of the samples only throws `std::invalid_argument` (copy the subset's samples into a
    // dataset of their own instead). A tree over none of them, like an empty dataset, gives the empty tree.
    template <typename ForwardedIndexer>
    auto make_tree(ForwardedIndexer&& indexer) const;

    // The dual-tree Boruvka path: a query subtree against a reference subtree, pruned on both sides. It is
    // built on the dual-tree shortest-edge step, so it does not exist for a single-tree traverser: the
    // defaulted template argument below removes it from overload resolution there, which is what a
    // `requires` clause does on the C++23 branch. Leaving it declared and asserting inside would instantiate
    // it for the single-tree strategy as well.
    // The condition is spelled against `ForwardedIndexer` as well, so that it stays dependent on this
    // template's own parameter and is only substituted when the member is used.
    template <typename ForwardedIndexer,
              typename std::enable_if_t<search::is_dual_traverser_v<Traverser> &&
                                            std::is_same_v<std::decay_t<ForwardedIndexer>, Indexer>,
                                        bool> = true>
    auto make_tree_2(ForwardedIndexer&& indexer) const;

  private:
    // Whether the tree indexes none of the samples. Throws `std::invalid_argument` when it indexes some of them
    // but not all.
    template <typename ForwardedIndexer>
    static auto indexes_no_sample(const ForwardedIndexer& indexer) -> bool;

    void step_sequential(const Traverser& traverser, MSTBuilderType& mst_builder) const;

    // `core_distances` is null for the plain Euclidean MST and set for the mutual reachability one.
    void step_sequential(const Traverser&              traverser,
                         const CoreDistancesArrayType* core_distances,
                         MSTBuilderType&               mst_builder) const;

    using NodePtr        = typename Indexer::NodePtr;
    using EdgeBufferType = search::buffer::EdgesBuffer<Indexer, Indexer>;

    // Merge the per-component shortest edges of one Boruvka step into the builder. The buffer works in
    // squared space, so the weight is converted back once per merged edge.
    void merge_shortest_edges(const ComponentShortestEdgesType& component_shortest_edges,
                              MSTBuilderType&                   mst_builder) const;

    // Boruvka's first step, where every sample is its own component, is the nearest-neighbour search the
    // core distances have just run. Take it from the neighbours those queries kept, and report whether
    // every sample's edge could be proven to be its shortest one. On false nothing is merged.
    auto merge_first_step_from_neighborhood(
        const Traverser&                                                                         traverser,
        const datastruct::mst::SquaredCoreDistanceNeighborhood<typename Traverser::IndexerType>& neighborhood,
        MSTBuilderType& mst_builder) const -> bool;

    void step_dual_tree_sequential(const Traverser&                     traverser,
                                   const SquaredCoreDistancesArrayType& squared_core_distances,
                                   ComponentShortestEdgesType&          component_shortest_edges,
                                   MSTBuilderType&                      mst_builder) const;

    void step_dual_tree_parallel(const Traverser&                              traverser,
                                 const SquaredCoreDistancesArrayType&          squared_core_distances,
                                 const std::vector<NodePtr>&                   query_nodes,
                                 std::vector<std::unique_ptr<EdgeBufferType>>& edge_buffers,
                                 ComponentShortestEdgesType&                   component_shortest_edges,
                                 MSTBuilderType&                               mst_builder) const;

    // Disjoint query nodes that together cover every sample, about `target_count` of them. Handing out
    // whole subtrees instead of single leaves keeps the internal query nodes and their bounds, so a
    // reference subtree can still be pruned against a query subtree rather than against one leaf.
    static void collect_query_nodes(const NodePtr& root, std::size_t target_count, std::vector<NodePtr>& nodes);

    // Query subtrees handed out per thread and per step. Enough of them to balance the dynamic schedule,
    // few enough that the subtrees stay large and the query-side bounds keep pruning whole groups of leaves.
    // Measured at 6 threads: 16 per thread is 7 to 14% faster than 4 (dual-tree MST, leaf 40).
    static constexpr std::size_t kQueryNodesPerThread = 16;

    Options options_;
};

template <typename Traverser>
BoruvkasAlgorithm<Traverser>::BoruvkasAlgorithm(const Options& options)
  : options_{options} {}

template <typename Traverser>
BoruvkasAlgorithm<Traverser>& BoruvkasAlgorithm<Traverser>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Traverser>
template <typename ForwardedIndexer>
auto BoruvkasAlgorithm<Traverser>::indexes_no_sample(const ForwardedIndexer& indexer) -> bool {
    const auto n_indexed = indexer.samples_in_tree_order().size();

    if (n_indexed != 0 && n_indexed != indexer.n_samples()) {
        throw std::invalid_argument(
            "FFCL: the minimum spanning tree needs a tree over every sample, the tree indexes " +
            std::to_string(n_indexed) + " of " + std::to_string(indexer.n_samples()) +
            ". Build the tree over all the indices, or over a copy of the subset's samples.");
    }
    return n_indexed == 0;
}

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::step_sequential(const Traverser& traverser, MSTBuilderType& mst_builder) const {
    step_sequential(traverser, nullptr, mst_builder);
}

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::step_sequential(const Traverser&              traverser,
                                                   const CoreDistancesArrayType* core_distances,
                                                   MSTBuilderType&               mst_builder) const {
    // The shortest edge of every component, in a flat array indexed by the component representative. The
    // datasets are shuffled, so a hash map keyed by representative is a lookup per query for no reason.
    auto components_closest_edge = ComponentShortestEdgesType(traverser.n_samples());

    // Query the samples in tree order rather than in index order. The leaves are contiguous in the index
    // array, so consecutive queries walk the same nodes and the tree stays warm; the results are stored by
    // component, so nothing depends on the order.
    const auto index_range = traverser.indexer().samples_in_tree_order();
    const auto n_queries   = index_range.size();

    // The union-find is fixed for the whole step, so every sample's component is resolved once here rather
    // than once per candidate the buffers look at.
    auto representatives = std::vector<IndexType>(traverser.n_samples());

    for (std::size_t index = 0; index < representatives.size(); ++index) {
        representatives[index] =
            mst_builder.get_union_find_const_ref().find_without_compression(static_cast<IndexType>(index));
    }
    for (std::size_t query_position = 0; query_position < n_queries; ++query_position) {
        const auto query_index              = static_cast<IndexType>(index_range[query_position]);
        const auto component_representative = representatives[query_index];

        // initialize a nearest neighbor buffer to compare the query_index with sample indices that don't belong to
        // the same component using the UnionFind data structure
        auto nn_buffer_query = search::buffer::WithUnionFind(traverser.features_range_first(query_index),
                                                             traverser.features_range_last(query_index),
                                                             mst_builder.get_union_find_const_ref(),
                                                             component_representative,
                                                             static_cast<IndexType>(1));

        nn_buffer_query.set_representatives(representatives.data());

        if (core_distances) {
            // Rank the candidates by mutual reachability, not by Euclidean distance: the Euclidean nearest
            // neighbour of a sample is not necessarily its mutual-reachability-nearest one, so ranking by
            // the raw distance would merge components through edges that are not their cheapest. The plane
            // test stays valid because mutual reachability is never smaller than the Euclidean distance.
            nn_buffer_query.set_core_distances(core_distances->data(), query_index);
        }
        // Seed the query with the component's lightest edge found so far. Only a strictly lighter edge can
        // change the component, so everything at or above that weight is pruned away. A sample whose own
        // core distance already reaches the seed cannot produce a lighter edge at all (mutual reachability
        // is never below either core distance) and is skipped outright.
        if (components_closest_edge.has_edge(component_representative)) {
            const auto& component_edge = components_closest_edge.edge(component_representative);

            if (core_distances && (*core_distances)[query_index] >= std::get<2>(component_edge)) {
                continue;
            }
            nn_buffer_query.seed(std::get<1>(component_edge), std::get<2>(component_edge));
        }
        const auto nn_buffer_result = traverser(std::move(nn_buffer_query));

        // the furthest nearest neighbor is also the closest in this case since we query only 1 neighbor
        const auto nearest_neighbor_index = nn_buffer_result.furthest_index();
        // already the mutual reachability distance when core distances are set, so it is used as it is
        const auto nearest_neighbor_distance = nn_buffer_result.furthest_distance();

        components_closest_edge.offer(
            component_representative,
            datastruct::mst::make_edge(query_index, nearest_neighbor_index, nearest_neighbor_distance));
    }
    // merge components based on the best edges found in each component so far
    for (const auto& component_representative : components_closest_edge.components()) {
        const auto& edge = components_closest_edge.edge(component_representative);
        assert(std::get<2>(edge) < common::infinity<ValueType>());
        mst_builder.merge_components(edge);
    }
}

template <typename Traverser>
template <typename ForwardedIndexer>
auto BoruvkasAlgorithm<Traverser>::make_tree(ForwardedIndexer&& indexer) const {
    ffcl::common::Timer<ffcl::common::Nanoseconds> timer;

    MSTBuilderType mst_builder(indexer.n_samples());

    // An empty input, a tree over no sample and a single sample have no edge: return the empty tree before
    // the core distances and the search are set up for them.
    if (indexes_no_sample(indexer) || indexer.n_samples() < 2) {
        return std::move(mst_builder).minimum_spanning_tree();
    }

    const auto traverser = Traverser(std::forward<ForwardedIndexer>(indexer));

    // compute the core distances only if knn > 1 -> k_nearest_reachability_distance is activated
    if (options_.k_nearest_neighbors_ > 1) {
        const auto core_distances =
            datastruct::mst::make_static_core_distances(traverser, options_.k_nearest_neighbors_);

        // A Boruvka step halves the number of components at worst, so `n_samples` steps always suffice on
        // finite input. The bound is a safety net: a non-finite edge weight would otherwise leave the
        // component count unchanged and spin here forever.
        for (std::size_t step = 0; step <= traverser.n_samples() && mst_builder.n_components() > 1; ++step) {
            step_sequential(traverser, &core_distances, mst_builder);
        }
    } else {
        for (std::size_t step = 0; step <= traverser.n_samples() && mst_builder.n_components() > 1; ++step) {
            step_sequential(traverser, mst_builder);
        }
    }
    if (mst_builder.n_components() > 1) {
        throw std::runtime_error("FFCL: Boruvka did not converge; the samples are not finite.");
    }
    return std::move(mst_builder).minimum_spanning_tree();
}

// ---

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::step_dual_tree_sequential(
    const Traverser&                     traverser,
    const SquaredCoreDistancesArrayType& squared_core_distances,
    ComponentShortestEdgesType&          component_shortest_edges,
    MSTBuilderType&                      mst_builder) const {
    // The MST has to be built on the mutual reachability distances, not on the raw ones, otherwise
    // `k_nearest_neighbors > 1` has no effect on the dual-tree path.
    component_shortest_edges.clear();

    const auto& component_to_shortest_edges = traverser.dtt_shortest_edge(traverser.indexer(),
                                                                          mst_builder.get_union_find_const_ref(),
                                                                          squared_core_distances.data());

    for (const auto& edge : component_to_shortest_edges) {
        component_shortest_edges.offer(static_cast<IndexType>(std::get<0>(edge)), edge);
    }
    merge_shortest_edges(component_shortest_edges, mst_builder);
}

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::merge_shortest_edges(const ComponentShortestEdgesType& component_shortest_edges,
                                                        MSTBuilderType&                   mst_builder) const {
    for (const auto& component : component_shortest_edges.components()) {
        const auto& edge = component_shortest_edges.edge(component);
        // The buffer works in squared space. Floating point cancellation can leave a tiny negative value for
        // near-coincident samples, so the argument is clamped before the square root.
        const auto squared_weight = std::max(ValueType{}, std::get<2>(edge));

        mst_builder.merge_components(
            ffcl::datastruct::mst::make_edge(std::get<0>(edge), std::get<1>(edge), std::sqrt(squared_weight)));
    }
}

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::collect_query_nodes(const NodePtr&        root,
                                                       std::size_t           target_count,
                                                       std::vector<NodePtr>& nodes) {
    nodes.clear();
    nodes.emplace_back(root);

    // Split the frontier level by level until there are enough disjoint subtrees. A leaf cannot be split,
    // so an unbalanced tree simply stops at its leaves.
    while (nodes.size() < target_count) {
        auto next_nodes = std::vector<NodePtr>{};
        bool can_split  = false;
        next_nodes.reserve(2 * nodes.size());

        for (const auto& node : nodes) {
            if (node->is_leaf()) {
                next_nodes.emplace_back(node);
                continue;
            }
            next_nodes.emplace_back(node->left_);
            next_nodes.emplace_back(node->right_);
            can_split = true;
        }
        if (!can_split) {
            break;
        }
        nodes = std::move(next_nodes);
    }
}

template <typename Traverser>
void BoruvkasAlgorithm<Traverser>::step_dual_tree_parallel(const Traverser&                     traverser,
                                                           const SquaredCoreDistancesArrayType& squared_core_distances,
                                                           const std::vector<NodePtr>&          query_nodes,
                                                           std::vector<std::unique_ptr<EdgeBufferType>>& edge_buffers,
                                                           ComponentShortestEdgesType& component_shortest_edges,
                                                           MSTBuilderType&             mst_builder) const {
#if !defined(_OPENMP) || !defined(THREADS_ENABLED) || THREADS_ENABLED != true
    // No OpenMP available: the parallel step degrades to the sequential one.
    common::ignore_parameters(query_nodes, edge_buffers);
    step_dual_tree_sequential(traverser, squared_core_distances, component_shortest_edges, mst_builder);
#else
    // The dual-tree descent has no shared mutable state on the reference side: the candidate of a sample is
    // only ever touched by the thread that owns the query node containing it, and the node bounds are per
    // buffer. So the step is parallelised over disjoint query nodes, each thread running the reference
    // descent for its own nodes with its own buffer. The per-component shortest edges are reduced and
    // merged sequentially afterwards, which keeps the union-find single threaded.
    //
    // Each thread prepares its own buffer inside the region: the preparation resolves the component of
    // every sample and seeds the buffer, both O(n), so doing it once per thread per step is the cheapest
    // place for it. Preparing the buffers one after another outside the region would serialise that work.
    //
    // The buffers already hold the core distances, so the array itself is not needed here.
    common::ignore_parameters(squared_core_distances);

    component_shortest_edges.clear();

#pragma omp parallel
    {
        const auto thread_index = common::thread_index();

        // the buffers were sized by `omp_get_max_threads()`, which bounds any team size
        assert(thread_index < edge_buffers.size());
        auto& edge_buffer = *edge_buffers[thread_index];

        edge_buffer.prepare();

#pragma omp for schedule(dynamic, 1)
        for (std::size_t node_index = 0; node_index < query_nodes.size(); ++node_index) {
            traverser.dtt_shortest_edge({query_nodes[node_index]}, edge_buffer);
        }
    }
    // Reduce the per-thread candidates through the flat array indexed by component. The order of the
    // reduction does not matter: `offer` keeps the lightest edge of a component.
    for (const auto& edge_buffer : edge_buffers) {
        for (const auto& component : edge_buffer->components_with_edge()) {
            component_shortest_edges.offer(component, edge_buffer->component_best_edge(component));
        }
    }
    merge_shortest_edges(component_shortest_edges, mst_builder);
#endif
}

template <typename Traverser>
auto BoruvkasAlgorithm<Traverser>::merge_first_step_from_neighborhood(
    const Traverser&                                                                         traverser,
    const datastruct::mst::SquaredCoreDistanceNeighborhood<typename Traverser::IndexerType>& neighborhood,
    MSTBuilderType& mst_builder) const -> bool {
    const auto n_samples  = traverser.n_samples();
    const auto n_features = traverser.n_features();
    const auto samples    = traverser.indexer().begin();

    if (n_samples < 2) {
        return true;
    }
    auto edges = std::vector<EdgeType>{};
    edges.reserve(n_samples);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto sample_first = samples + static_cast<std::ptrdiff_t>(sample_index * n_features);
        const auto sample_last  = sample_first + static_cast<std::ptrdiff_t>(n_features);

        const auto squared_core = neighborhood.squared_core_distances[sample_index];

        auto best_index      = static_cast<IndexType>(sample_index);
        auto best_weight     = common::infinity<ValueType>();
        auto nearest_squared = common::infinity<ValueType>();

        for (std::size_t position = 0; position < neighborhood.n_neighbors; ++position) {
            const auto candidate = neighborhood.neighbors[sample_index * neighborhood.n_neighbors + position];

            if (static_cast<std::size_t>(candidate) == sample_index) {
                continue;
            }
            const auto candidate_first  = samples + static_cast<std::ptrdiff_t>(candidate * n_features);
            const auto squared_distance = common::math::heuristics::squared_euclidean_distance(
                sample_first,
                sample_last,
                candidate_first,
                candidate_first + static_cast<std::ptrdiff_t>(n_features));

            nearest_squared = std::min(nearest_squared, squared_distance);

            // the same weight the dual-tree base case would have computed for this pair
            const auto weight =
                common::math::heuristics::mutual_reachability_distance(squared_distance,
                                                                       squared_core,
                                                                       neighborhood.squared_core_distances[candidate]);

            if (weight < best_weight) {
                best_weight = weight;
                best_index  = candidate;
            }
        }
        // No edge can weigh less than the sample's own core distance or its distance to its nearest
        // neighbour. An edge that reaches that bound is proven to be the sample's shortest one.
        const auto lower_bound = std::max(nearest_squared, squared_core);

        if (!(best_weight <= lower_bound)) {
            return false;
        }
        edges.emplace_back(ffcl::datastruct::mst::make_edge(static_cast<IndexType>(sample_index),
                                                            best_index,
                                                            std::max(ValueType{}, best_weight)));
    }
    for (const auto& edge : edges) {
        mst_builder.merge_components(
            ffcl::datastruct::mst::make_edge(std::get<0>(edge), std::get<1>(edge), std::sqrt(std::get<2>(edge))));
    }
    return true;
}

template <typename Traverser>
template <typename ForwardedIndexer,
          typename std::enable_if_t<search::is_dual_traverser_v<Traverser> &&
                                        std::is_same_v<std::decay_t<ForwardedIndexer>, typename Traverser::IndexerType>,
                                    bool>>
auto BoruvkasAlgorithm<Traverser>::make_tree_2(ForwardedIndexer&& indexer) const {
    MSTBuilderType forest(indexer.n_samples());

    // An empty input, a tree over no sample and a single sample have no edge: return the empty tree before
    // the core distances and the search are set up for them.
    if (indexes_no_sample(indexer) || indexer.n_samples() < 2) {
        return std::move(forest).minimum_spanning_tree();
    }

    const auto traverser = Traverser(std::forward<ForwardedIndexer>(indexer));

    const auto neighborhood =
        datastruct::mst::make_squared_core_distance_neighborhood(traverser, options_.k_nearest_neighbors_);

    const auto& squared_core_distances = neighborhood.squared_core_distances;

    // The first step is the most expensive one of the run: every sample is its own component, so every
    // sample searches the whole tree. The core-distance queries have just done the same search, so the
    // step is taken from their neighbours whenever every edge can be proven shortest.
    merge_first_step_from_neighborhood(traverser, neighborhood, forest);

    auto component_shortest_edges = ComponentShortestEdgesType(traverser.n_samples());

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    if (options_.parallel_execution_) {
        const auto n_threads = common::thread_count();

        // The buffers live for the whole MST and are only reset at each step, so the per-node core
        // distance minima they cache are computed once. They hold references to the query indexer and to
        // the union-find, both of which outlive them here.
        const auto& query_indexer = traverser.indexer();

        auto query_nodes = std::vector<NodePtr>{};
        collect_query_nodes(query_indexer.root(), kQueryNodesPerThread * n_threads, query_nodes);

        auto edge_buffers = std::vector<std::unique_ptr<EdgeBufferType>>{};
        edge_buffers.reserve(n_threads);

        for (std::size_t thread_index = 0; thread_index < n_threads; ++thread_index) {
            edge_buffers.emplace_back(
                std::make_unique<EdgeBufferType>(search::buffer::make_edge_buffer(query_indexer,
                                                                                  query_indexer,
                                                                                  forest.get_union_find_const_ref(),
                                                                                  squared_core_distances.data())));
        }
        // A Boruvka step halves the number of components at worst, so `n_samples` steps always suffice on
        // finite input; the bound is a safety net against a non-finite weight that never merges.
        for (std::size_t step = 0; step <= traverser.n_samples() && forest.n_components() > 1; ++step) {
            step_dual_tree_parallel(traverser,
                                    squared_core_distances,
                                    query_nodes,
                                    edge_buffers,
                                    component_shortest_edges,
                                    forest);
        }
        if (forest.n_components() > 1) {
            throw std::runtime_error("FFCL: Boruvka did not converge; the samples are not finite.");
        }
        return std::move(forest).minimum_spanning_tree();
    }
#endif
    for (std::size_t step = 0; step <= traverser.n_samples() && forest.n_components() > 1; ++step) {
        step_dual_tree_sequential(traverser, squared_core_distances, component_shortest_edges, forest);
    }
    if (forest.n_components() > 1) {
        throw std::runtime_error("FFCL: Boruvka did not converge; the samples are not finite.");
    }
    return std::move(forest).minimum_spanning_tree();
}

}  // namespace ffcl
