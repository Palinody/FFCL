#pragma once

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/search/buffer/Unsorted.hpp"

#include "ffcl/datastruct/bounds/Ball.hpp"

#include "ffcl/search/Search.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include "ffcl/datastruct/vector/FeaturesVector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

template <typename Indexer>
class DBSCAN {
  public:
    using LabelType = typename Indexer::IndexType;
    using DataType  = typename Indexer::DataType;

    using SamplesIteratorType = typename Indexer::SamplesIteratorType;

    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");
    static_assert(common::is_random_access_iterator_v<SamplesIteratorType>,
                  "SamplesIteratorType must be a random access iterator");

    struct Options {
        Options() = default;

        Options(const Options&) = default;

        Options& min_samples(std::size_t min_samples) {
            min_samples_ = min_samples;
            return *this;
        }

        Options& radius(const DataType& radius) {
            radius_ = radius;
            return *this;
        }

        Options& operator=(const Options& options) {
            min_samples_ = options.min_samples_;
            radius_      = options.radius_;
            return *this;
        }

        std::size_t min_samples_ = 5;
        DataType    radius_      = 0.1;
    };

  public:
    DBSCAN() = default;

    DBSCAN(const Options& options);

    DBSCAN(const DBSCAN&) = delete;

    DBSCAN<Indexer>& set_options(const Options& options);

    /**
     * @brief Predicts the cluster label of a range of indices in a global dataset.
     *
     * The client can use a subset of indices in the dataset that needs to be explored, or the entire range of the
     * indices vector. The indices point to samples in the global dataset. The range of indices specifies the portion of
     * the dataset to cluster, which can range from the empty set to [index.begin(), index.end()] or any variation in
     * between.
     *
     * @param indexer the indexer that was used to index the dataset and rearranged the index
     * @return auto std::vector<LabelType> that has the same length as the input index range:
     * std::distance(global_index_first, global_index_last)
     */
    auto predict(Indexer&& indexer) const;

    /**
     * @brief Predicts the cluster label of every sample of a flat sample array.
     *
     * The same clustering as `predict(Indexer&&)`, but the indexer is built here and only when it is
     * needed: the grid path works on the samples directly, so a caller that has no other use for the
     * tree does not pay for building it. The tree is built for more than `kMaxGridFeatures` features,
     * for a radius of zero, and for a grid whose keys would not fit in 64 bits.
     *
     * @param samples_range_first first element of the flat, row-major sample array
     * @param samples_range_last one past the last element of the sample array
     * @param n_features number of features per sample
     * @param indexer_options options of the indexer built for the tree path
     * @return auto std::vector<LabelType> with one label per sample
     */
    auto predict(SamplesIteratorType               samples_range_first,
                 SamplesIteratorType               samples_range_last,
                 std::size_t                       n_features,
                 const typename Indexer::Options&  indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    using GridType      = datastruct::grid::SparseGrid<SamplesIteratorType, DataType>;
    using StencilType   = datastruct::grid::CellStencil;
    using AdjacencyType = datastruct::grid::CellAdjacency<GridType>;

    using NodePtr = typename Indexer::NodePtr;

    enum class SampleStatus : LabelType { noise = 0 };

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    // Whether the grid can be used at all for this number of features and this radius.
    auto grid_is_worth_it(std::size_t n_features) const -> bool;

    // The tree path: the three parallel phases when several threads are available, the frontier
    // expansion otherwise. Used for more than `GridType::kMaxGridFeatures` features and for a grid whose
    // keys would not fit in 64 bits.
    auto predict_tree(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The original frontier expansion, kept as the general fallback for dimensions where a grid is not
    // worth it, for a grid whose keys would not fit in 64 bits, and for a single thread.
    auto predict_frontier(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The same clustering as `predict_frontier`, in three independent phases over the tree: mark the core
    // samples, connect the core samples with a lock-free union-find, then assign the labels. The phases do
    // a little more distance work than the frontier, so they only pay off with several threads.
    auto predict_tree_phases(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // Calls `visitor(sample_index)` for every sample of the subtree of `node` that is strictly within the
    // radius of the query, and stops as soon as `visitor` returns true. Returns whether it stopped.
    //
    // The phases below only need a visiting order and a stopping rule, never the neighbourhood itself, so
    // they walk the tree directly instead of collecting candidates into a buffer: no allocation, no
    // per-candidate bookkeeping, and a visitor can abandon a query as soon as it has its answer.
    template <typename QueryIterator, typename Visitor>
    static bool visit_within_radius(const Indexer&       indexer,
                                    const NodePtr&       node,
                                    const QueryIterator& query_first,
                                    const QueryIterator& query_last,
                                    const DataType&      squared_radius,
                                    Visitor&&            visitor);

    template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
    void predict_inner(NeighborsIndices&                neighbors_indices,
                       VisitedIndices&                  visited_indices,
                       Predictions&                     predictions,
                       const LabelType&                 cluster_label,
                       const LabelType&                 entry_point_index,
                       const search::Searcher<Indexer>& searcher) const;

    // --- grid phases -----------------------------------------------------------------------------
    //
    // The samples are bucketed into cells whose diagonal is below the radius, so every pair of samples
    // in one cell is a neighbour without any distance computation. Core points are found cell by cell,
    // connected with a union-find over core-core pairs, and the labels are assigned afterwards: core
    // samples take their component's label, the others take the label of the earliest component that
    // reaches them, or stay noise.

    auto predict_grid(const GridType& grid, const AdjacencyType& adjacency) const -> std::vector<LabelType>;

    // Squared Euclidean distance between two samples of the grid, in the grid's own feature count.
    auto squared_distance(const GridType& grid, std::size_t left_index, std::size_t right_index) const -> DataType;

    // Phase 1: the samples whose neighbourhood holds more than `min_samples` samples. Returns whether
    // the per-cell candidate bound was used, which the later phases need.
    auto mark_core_samples(const GridType&       grid,
                           const AdjacencyType&  adjacency,
                           std::vector<char>&    core,
                           std::vector<char>&    cell_is_dense) const -> bool;

    // Phase 2: the cells that hold at least one core sample.
    void mark_core_cells(const GridType& grid, const std::vector<char>& core, std::vector<char>& cell_has_core) const;

    // Phase 2: the cells whose own or neighbouring cells hold a core sample. A non-core sample outside
    // of that region is noise and does not have to look at its neighbourhood at all.
    void mark_cells_near_core(const GridType&       grid,
                              const AdjacencyType&  adjacency,
                              const std::vector<char>& cell_has_core,
                              bool                     use_bounds,
                              std::vector<char>&       cell_has_core_nearby) const;

    // Phase 2: the union-find over cells.
    void connect_core_cells(const GridType&                              grid,
                            const AdjacencyType&                         adjacency,
                            const std::vector<char>&                     core,
                            const std::vector<char>&                     cell_has_core,
                            datastruct::ConcurrentUnionFind<LabelType>& union_find) const;

    // Phase 3: number the components by their smallest core sample index, which is exactly the order in
    // which the sequential frontier expansion discovers them.
    void number_components(const GridType&                                   grid,
                           const std::vector<char>&                          core,
                           const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                           std::vector<LabelType>&                           component_label) const;

    // Phase 3: give every core sample its component's label and remember the smallest label of every
    // cell.
    void label_core_samples(const GridType&                                   grid,
                            const std::vector<char>&                          core,
                            const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                            const std::vector<LabelType>&                     component_label,
                            std::vector<LabelType>&                           core_label,
                            std::vector<LabelType>&                           cell_min_label,
                            std::vector<LabelType>&                           predictions) const;

    // Phase 3: a non-core sample takes the smallest label among the core samples within the radius.
    void label_border_samples(const GridType&           grid,
                              const AdjacencyType&      adjacency,
                              const std::vector<char>&  core,
                              const std::vector<char>&  cell_has_core_nearby,
                              const std::vector<LabelType>& core_label,
                              const std::vector<LabelType>& cell_min_label,
                              std::vector<LabelType>&   predictions) const;

    Options options_;
};

// =================================================================================================
//  Entry points
// =================================================================================================

template <typename Indexer>
DBSCAN<Indexer>::DBSCAN(const Options& options)
  : options_{options} {}

template <typename Indexer>
DBSCAN<Indexer>& DBSCAN<Indexer>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Indexer>
auto DBSCAN<Indexer>::grid_is_worth_it(const std::size_t n_features) const -> bool {
    return n_features > 0 && n_features <= GridType::kMaxGridFeatures && options_.radius_ > static_cast<DataType>(0);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(Indexer&& indexer) const {
    const auto searcher = search::Searcher(std::forward<Indexer>(indexer));

    const std::size_t n_samples  = searcher.n_samples();
    const std::size_t n_features = searcher.n_features();

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    if (grid_is_worth_it(n_features)) {
        auto grid = GridType{};
        // The indexer already holds the flat sample array, so the grid only needs its first element.
        if (grid.build(searcher.features_range_first(0), n_samples, n_features, options_.radius_)) {
            const auto stencil = StencilType(grid.dim(), grid.reach(), grid.gap_limit(), grid.strides(), grid.row_strides());
            auto       adjacency = AdjacencyType{};
            adjacency.build(grid, stencil);
            return predict_grid(grid, adjacency);
        }
    }
    return predict_tree(searcher);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(const SamplesIteratorType          samples_range_first,
                              const SamplesIteratorType          samples_range_last,
                              const std::size_t                  n_features,
                              const typename Indexer::Options&   indexer_options) const -> std::vector<LabelType> {
    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    if (grid_is_worth_it(n_features)) {
        auto grid = GridType{};
        if (grid.build(samples_range_first, n_samples, n_features, options_.radius_)) {
            const auto stencil = StencilType(grid.dim(), grid.reach(), grid.gap_limit(), grid.strides(), grid.row_strides());
            auto       adjacency = AdjacencyType{};
            adjacency.build(grid, stencil);
            return predict_grid(grid, adjacency);
        }
    }

    // The tree is only built here: the grid path above never touches it.
    auto indices = std::vector<LabelType>(n_samples);
    std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

    auto indexer =
        Indexer(indices.begin(), indices.end(), samples_range_first, samples_range_last, n_features, indexer_options);

    return predict_tree(search::Searcher(std::move(indexer)));
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_tree(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    if (common::thread_count() > 1) {
        return predict_tree_phases(searcher);
    }
    return predict_frontier(searcher);
}

// =================================================================================================
//  Tree path
// =================================================================================================

template <typename Indexer>
auto DBSCAN<Indexer>::predict_frontier(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    // the total number of samples that will be searched by index
    const std::size_t n_samples = searcher.n_samples();

    // vector keeping track of the cluster label for each index specified by the global index range
    auto predictions = std::vector<LabelType>(n_samples);

    // initialize the initial cluster counter that's in [0, n_samples)
    auto cluster_label = static_cast<LabelType>(SampleStatus::noise);

    // boolean buffer that keep tracks of the samples that have been already visited
    auto visited_indices = std::make_unique<bool[]>(n_samples);

    // entry_point_candidate_index is the first sample index that is a candidate to initiate a cluster
    for (std::size_t entry_point_candidate_index = 0; entry_point_candidate_index < n_samples;
         ++entry_point_candidate_index) {
        // process the current sample only if it's not visited
        if (!visited_indices[entry_point_candidate_index]) {
            // mark the current sample index as visited
            visited_indices[entry_point_candidate_index] = true;
            // we construct a ball (in hyperspace) object that will be used to query nearby samples
            auto ball_view = datastruct::bounds::BallView(searcher.features_range_first(entry_point_candidate_index),
                                                          searcher.features_range_last(entry_point_candidate_index),
                                                          options_.radius_);
            // the ball view object is passed to a buffer that's used by the searcher to query and accumulate the
            // nearby objects
            auto nn_buffer_query = searcher(search::buffer::Unsorted(std::move(ball_view)));
            // if the nearby samples caught in the ball are dense enough
            if (nn_buffer_query.size() > options_.min_samples_) {
                // we get a new cluster
                ++cluster_label;
                // and assign the cluster label to the initial sample that formed a new cluster
                predictions[entry_point_candidate_index] = cluster_label;
                // we retrieve the nearby samples indices
                auto neighbors_indices = std::move(nn_buffer_query).indices();
                // Every sample joins the frontier at most once. The visited flag is set when a sample is
                // queued rather than when it is dequeued, so a sample reachable from many of its
                // neighbours is not queued again by each of them: the frontier stays the size of the
                // cluster instead of the number of its edges.
                for (const auto& neighbor_index : neighbors_indices) {
                    visited_indices[neighbor_index] = true;
                }
                // neighbors_indices will be populated with all the nearby samples that satisfy the density criterion
                predict_inner(neighbors_indices,
                              visited_indices,
                              predictions,
                              cluster_label,
                              static_cast<LabelType>(entry_point_candidate_index),
                              searcher);
            } else {
                predictions[entry_point_candidate_index] = static_cast<LabelType>(SampleStatus::noise);
            }
        }
    }
    return predictions;
}

template <typename Indexer>
template <typename QueryIterator, typename Visitor>
bool DBSCAN<Indexer>::visit_within_radius(const Indexer&       indexer,
                                          const NodePtr&       node,
                                          const QueryIterator& query_first,
                                          const QueryIterator& query_last,
                                          const DataType&      squared_radius,
                                          Visitor&&            visitor) {
    // every sample of the node is at least this far away: nothing of it is strictly within the radius
    if (!(datastruct::bounds::squared_min_distance(query_first, query_last, node->bound_) < squared_radius)) {
        return false;
    }
    if (node->is_leaf()) {
        const auto n_features = indexer.n_features();

        for (auto index_it = node->indices_range_.first(); index_it != node->indices_range_.last(); ++index_it) {
            const auto sample_first = indexer.begin() + static_cast<std::ptrdiff_t>(*index_it * n_features);

            const auto squared_distance = common::math::heuristics::squared_auto_distance(
                query_first, query_last, sample_first, sample_first + n_features);

            if (squared_distance < squared_radius && visitor(static_cast<std::size_t>(*index_it))) {
                return true;
            }
        }
        return false;
    }
    // the child on the query's side of the cut first, so the visitors that stop early finish sooner
    const auto axis       = static_cast<std::size_t>(node->cut_axis_feature_index_);
    const auto split      = node->cut_value_;
    const bool go_left    = query_first[axis] < split;
    const auto near_child = go_left ? node->left_ : node->right_;
    const auto far_child  = go_left ? node->right_ : node->left_;

    return visit_within_radius(indexer, near_child, query_first, query_last, squared_radius, visitor) ||
           visit_within_radius(indexer, far_child, query_first, query_last, squared_radius, visitor);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_tree_phases(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    const std::size_t n_samples      = searcher.n_samples();
    const DataType    squared_radius = options_.radius_ * options_.radius_;
    const std::size_t core_threshold = options_.min_samples_ + 1;

    const auto&       indexer = searcher.indexer();
    const auto        root    = indexer.root();
    const auto        n_features = indexer.n_features();
    const auto        samples_first = indexer.begin();

    // The samples are visited in tree order, leaf after leaf: consecutive queries are spatially close and
    // walk the same nodes, which stay in cache. No phase depends on the visiting order. Internal nodes own
    // no sample, so the order spans from the leftmost leaf's first index to the rightmost leaf's last one;
    // index order is the fallback when the leaves do not cover the samples contiguously.
    const auto tree_order = indexer.samples_in_tree_order();
    const auto sample_at  = [&tree_order](std::size_t order_index) {
        return tree_order.empty() ? order_index : static_cast<std::size_t>(tree_order[order_index]);
    };
    const auto query_first = [&](std::size_t sample_index) {
        return samples_first + static_cast<std::ptrdiff_t>(sample_index * n_features);
    };
    const auto query_last = [&](std::size_t sample_index) { return query_first(sample_index) + n_features; };

    // --- phase 1: core samples ---------------------------------------------------------------------
    // Every sample counts its own neighbourhood and writes only its own flag. The walk stops as soon as
    // the sample is known to be core, so the rest of its neighbourhood is never looked at.
    auto core = std::vector<char>(n_samples, 0);

    common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto  sample_index = sample_at(order_index);
        std::size_t n_neighbours = 0;

        visit_within_radius(indexer,
                            root,
                            query_first(sample_index),
                            query_last(sample_index),
                            squared_radius,
                            [&n_neighbours, core_threshold](std::size_t) {
                                return ++n_neighbours >= core_threshold;
                            });

        core[sample_index] = n_neighbours >= core_threshold ? char{1} : char{0};
    });

    // --- phase 2: connectivity of the core samples --------------------------------------------------
    // Each core sample merges itself with the core samples of its neighbourhood. Only the neighbours with
    // a smaller index are merged, so every core pair is handled once. The union-find is lock free and
    // links the larger root under the smaller one, so a component's root is its smallest core sample.
    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_samples);

    common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (!core[sample_index]) {
            return;
        }
        visit_within_radius(indexer,
                            root,
                            query_first(sample_index),
                            query_last(sample_index),
                            squared_radius,
                            [&](std::size_t neighbour_index) {
                                if (neighbour_index < sample_index && core[neighbour_index]) {
                                    union_find.merge(static_cast<LabelType>(sample_index),
                                                     static_cast<LabelType>(neighbour_index));
                                }
                                return false;
                            });
    });

    // --- phase 3: labels ---------------------------------------------------------------------------
    // A component's root is its smallest core sample index, so numbering the roots in index order is
    // exactly the order in which the sequential frontier expansion discovers the clusters.
    auto      predictions = std::vector<LabelType>(n_samples, static_cast<LabelType>(SampleStatus::noise));
    LabelType next_label  = 0;

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (core[sample_index] && union_find.find(static_cast<LabelType>(sample_index)) == sample_index) {
            predictions[sample_index] = ++next_label;
        }
    }
    // a core sample takes its component's label, which the root already carries
    common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            predictions[sample_index] = predictions[union_find.find(static_cast<LabelType>(sample_index))];
        }
    });
    // A non-core sample belongs to the first cluster that reaches it. The frontier expands one cluster to
    // completion before starting the next, so that is the smallest label among its core neighbours; a
    // non-core sample without a core neighbour stays noise.
    common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            return;
        }
        auto best_label = static_cast<LabelType>(SampleStatus::noise);

        visit_within_radius(indexer,
                            root,
                            query_first(sample_index),
                            query_last(sample_index),
                            squared_radius,
                            [&](std::size_t neighbour_index) {
                                if (!core[neighbour_index]) {
                                    return false;
                                }
                                const auto neighbour_label = predictions[neighbour_index];

                                if (best_label == static_cast<LabelType>(SampleStatus::noise) ||
                                    neighbour_label < best_label) {
                                    best_label = neighbour_label;
                                }
                                // no cluster is numbered below the first one
                                return best_label == static_cast<LabelType>(1);
                            });

        predictions[sample_index] = best_label;
    });
    return predictions;
}

template <typename Indexer>
template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
void DBSCAN<Indexer>::predict_inner(NeighborsIndices&                neighbors_indices,
                                    VisitedIndices&                  visited_indices,
                                    Predictions&                     predictions,
                                    const LabelType&                 cluster_label,
                                    const LabelType&                 entry_point_index,
                                    const search::Searcher<Indexer>& searcher) const {
    // iterate over the samples that are assigned to the current cluster, appending the ones that are
    // discovered along the way
    for (std::size_t cluster_sample_index = 0; cluster_sample_index < neighbors_indices.size();
         ++cluster_sample_index) {
        const auto neighbor_index = neighbors_indices[cluster_sample_index];

        // every sample in the frontier is queued but not queried yet, except the entry point, which
        // was queried to open this cluster
        if (neighbor_index != entry_point_index) {
            auto ball_view = datastruct::bounds::BallView(searcher.features_range_first(neighbor_index),
                                                          searcher.features_range_last(neighbor_index),
                                                          options_.radius_);

            auto inner_neighbors_buffer = searcher(search::buffer::Unsorted(std::move(ball_view)));

            if (inner_neighbors_buffer.size() > options_.min_samples_) {
                auto inner_neighbors_indices = std::move(inner_neighbors_buffer).indices();

                // queue each newly discovered neighbor exactly once
                for (const auto& inner_neighbor_index : inner_neighbors_indices) {
                    if (!visited_indices[inner_neighbor_index]) {
                        visited_indices[inner_neighbor_index] = true;
                        neighbors_indices.push_back(inner_neighbor_index);

                    } else if (predictions[inner_neighbor_index] == static_cast<LabelType>(SampleStatus::noise)) {
                        // A border point: already visited, found not to be core, and labelled noise before
                        // any cluster reached it. It belongs to this cluster, but it is not core, so it
                        // does not expand the frontier. "Noise" is provisional until every core point has
                        // been expanded.
                        predictions[inner_neighbor_index] = cluster_label;
                    }
                }
            }
        }
        // assign neighbor_index to a cluster if its not already the case
        if (predictions[neighbor_index] == static_cast<LabelType>(SampleStatus::noise)) {
            predictions[neighbor_index] = cluster_label;
        }
    }
}

// =================================================================================================
//  Grid path
// =================================================================================================

template <typename Indexer>
auto DBSCAN<Indexer>::squared_distance(const GridType&   grid,
                                       const std::size_t left_index,
                                       const std::size_t right_index) const -> DataType {
    // The library's distance, unrolled for one to four features. It is the same one the balls, KMeans and
    // the tree DBSCAN use, so the grid and the tree agree on what a neighbour is for every feature type.
    const auto left  = grid.features_of(left_index);
    const auto right = grid.features_of(right_index);

    return common::math::heuristics::squared_auto_distance(left, left + grid.dim(), right, right + grid.dim());
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_grid(const GridType& grid, const AdjacencyType& adjacency) const
    -> std::vector<LabelType> {
    const std::size_t n_samples = grid.n_samples();
    const std::size_t n_cells   = grid.size();

    auto core          = std::vector<char>(n_samples, 0);
    auto cell_is_dense = std::vector<char>(n_cells, 0);

    const bool use_bounds = mark_core_samples(grid, adjacency, core, cell_is_dense);

    auto cell_has_core = std::vector<char>(n_cells, 0);
    mark_core_cells(grid, core, cell_has_core);

    auto cell_has_core_nearby = std::vector<char>(n_cells, use_bounds ? 0 : 1);
    mark_cells_near_core(grid, adjacency, cell_has_core, use_bounds, cell_has_core_nearby);

    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_cells);
    connect_core_cells(grid, adjacency, core, cell_has_core, union_find);

    auto predictions     = std::vector<LabelType>(n_samples, static_cast<LabelType>(SampleStatus::noise));
    auto component_label = std::vector<LabelType>(n_cells, static_cast<LabelType>(0));
    auto core_label      = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto cell_min_label  = std::vector<LabelType>(n_cells, std::numeric_limits<LabelType>::max());

    number_components(grid, core, union_find, component_label);

    label_core_samples(grid, core, union_find, component_label, core_label, cell_min_label, predictions);
    label_border_samples(grid, adjacency, core, cell_has_core_nearby, core_label, cell_min_label, predictions);

    return predictions;
}

template <typename Indexer>
auto DBSCAN<Indexer>::mark_core_samples(const GridType&      grid,
                                        const AdjacencyType& adjacency,
                                        std::vector<char>&   core,
                                        std::vector<char>&   cell_is_dense) const -> bool {
    const std::size_t min_samples = options_.min_samples_;
    const DataType    radius_sq   = options_.radius_ * options_.radius_;
    const std::size_t n_cells     = grid.size();

    common::parallel_for_indices(n_cells, kMinParallelSamples, [&](const std::size_t cell) {
        cell_is_dense[cell] = grid.cell_size(cell) > min_samples ? char{1} : char{0};
    });

    const auto total_candidates = common::parallel_sum_indices(
        n_cells, kMinParallelSamples, 0.0, [&](const std::size_t cell) {
            auto candidates = static_cast<double>(grid.cell_size(cell));
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                candidates += static_cast<double>(grid.cell_size(adjacency.neighbour_cells()[neighbour]));
            }
            return candidates;
        });

    // When the neighbourhood of a cell holds no more samples than `min_samples` on average, most cells
    // cannot produce a core point at all and the count can stop as soon as the remaining candidates
    // cannot reach the threshold. On denser data that bookkeeping only costs time, so it is skipped.
    const bool use_bounds = total_candidates / static_cast<double>(n_cells) <= static_cast<double>(min_samples);

    // Every cell writes the flags of its own samples only, so the cells are independent.
    common::parallel_for_indices(n_cells, kMinParallelSamples, [&](const std::size_t cell) {
        const auto begin     = grid.cell_start()[cell];
        const auto end       = grid.cell_start()[cell + 1];
        const auto cell_size = end - begin;

        if (cell_is_dense[cell]) {
            for (auto item = begin; item < end; ++item) {
                core[grid.cell_items()[item]] = 1;
            }
            return;
        }

        auto neighbourhood_size = cell_size;
        if (use_bounds) {
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                neighbourhood_size += grid.cell_size(adjacency.neighbour_cells()[neighbour]);
            }
            // The whole neighbourhood cannot hold enough samples: every sample of the cell is noise.
            if (neighbourhood_size <= min_samples) {
                return;
            }
        }

        for (auto item = begin; item < end; ++item) {
            const auto sample_index    = grid.cell_items()[item];
            auto       neighbour_count = cell_size;
            if (neighbour_count > min_samples) {
                core[sample_index] = 1;
                continue;
            }
            // candidates of the neighbouring cells that have not been looked at yet
            auto remaining = use_bounds ? neighbourhood_size - cell_size : std::size_t{0};
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
                for (auto other = grid.cell_start()[neighbour_cell]; other < grid.cell_start()[neighbour_cell + 1];
                     ++other) {
                    if (squared_distance(grid, sample_index, grid.cell_items()[other]) < radius_sq) {
                        ++neighbour_count;
                        if (neighbour_count > min_samples) {
                            break;
                        }
                    }
                }
                if (neighbour_count > min_samples) {
                    break;
                }
                if (use_bounds) {
                    remaining -= grid.cell_size(neighbour_cell);
                    // even counting every remaining candidate cannot reach the threshold
                    if (neighbour_count + remaining <= min_samples) {
                        break;
                    }
                }
            }
            core[sample_index] = neighbour_count > min_samples ? char{1} : char{0};
        }
    });

    return use_bounds;
}

template <typename Indexer>
void DBSCAN<Indexer>::mark_core_cells(const GridType&           grid,
                                      const std::vector<char>&  core,
                                      std::vector<char>&        cell_has_core) const {
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (core[sample_index]) {
            cell_has_core[grid.sample_cell()[sample_index]] = 1;
        }
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::mark_cells_near_core(const GridType&          grid,
                                           const AdjacencyType&     adjacency,
                                           const std::vector<char>& cell_has_core,
                                           const bool               use_bounds,
                                           std::vector<char>&       cell_has_core_nearby) const {
    if (!use_bounds) {
        return;
    }
    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        if (!cell_has_core[cell]) {
            continue;
        }
        cell_has_core_nearby[cell] = 1;
        for (auto neighbour = adjacency.neighbour_start()[cell]; neighbour < adjacency.neighbour_start()[cell + 1];
             ++neighbour) {
            cell_has_core_nearby[adjacency.neighbour_cells()[neighbour]] = 1;
        }
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::connect_core_cells(const GridType&                              grid,
                                         const AdjacencyType&                         adjacency,
                                         const std::vector<char>&                     core,
                                         const std::vector<char>&                     cell_has_core,
                                         datastruct::ConcurrentUnionFind<LabelType>& union_find) const {
    const DataType radius_sq = options_.radius_ * options_.radius_;

    // All core samples of a cell are within the radius of each other, so they form a clique and the
    // union-find can run over cells instead of samples. The neighbour lists are symmetric, so only the
    // pairs with the larger cell index are visited and each pair of neighbouring cells is handled once.
    // As soon as one core pair of two cells is within the radius the cells are connected and the
    // remaining pairs cannot change that, so the scan stops. A cell only ever merges with a larger one,
    // which the lock-free union-find handles concurrently.
    common::parallel_for_indices(grid.size(), kMinParallelSamples, [&](const std::size_t cell) {
        if (!cell_has_core[cell]) {
            return;
        }
        for (auto neighbour = adjacency.neighbour_start()[cell]; neighbour < adjacency.neighbour_start()[cell + 1];
             ++neighbour) {
            const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
            if (neighbour_cell <= cell || !cell_has_core[neighbour_cell]) {
                continue;
            }
            if (union_find.find(static_cast<LabelType>(cell)) ==
                union_find.find(static_cast<LabelType>(neighbour_cell))) {
                continue;
            }
            bool connected = false;
            for (auto item = grid.cell_start()[cell]; item < grid.cell_start()[cell + 1] && !connected; ++item) {
                const auto sample_index = grid.cell_items()[item];
                if (!core[sample_index]) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start()[neighbour_cell];
                     neighbour_item < grid.cell_start()[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items()[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance(grid, sample_index, neighbour_index) < radius_sq) {
                        union_find.merge(static_cast<LabelType>(cell), static_cast<LabelType>(neighbour_cell));
                        connected = true;
                        break;
                    }
                }
            }
        }
    });
}

template <typename Indexer>
void DBSCAN<Indexer>::number_components(const GridType&                                   grid,
                                        const std::vector<char>&                          core,
                                        const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                                        std::vector<LabelType>&                           component_label) const {
    LabelType next_label = 0;

    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto root = union_find.find(static_cast<LabelType>(grid.sample_cell()[sample_index]));
        if (component_label[root] == static_cast<LabelType>(0)) {
            component_label[root] = ++next_label;
        }
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::label_core_samples(const GridType&                                   grid,
                                         const std::vector<char>&                          core,
                                         const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                                         const std::vector<LabelType>&                     component_label,
                                         std::vector<LabelType>&                           core_label,
                                         std::vector<LabelType>&                           cell_min_label,
                                         std::vector<LabelType>&                           predictions) const {
    common::parallel_for_indices(grid.n_samples(), kMinParallelSamples, [&](const std::size_t sample_index) {
        if (!core[sample_index]) {
            return;
        }
        const auto cell_index     = grid.sample_cell()[sample_index];
        const auto label          = component_label[union_find.find(static_cast<LabelType>(cell_index))];
        core_label[sample_index]  = label;
        predictions[sample_index] = label;
    });
    // the smallest label of every cell, which a border sample of the cell can take without a query
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto cell_index = grid.sample_cell()[sample_index];

        cell_min_label[cell_index] = std::min(cell_min_label[cell_index], core_label[sample_index]);
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::label_border_samples(const GridType&               grid,
                                           const AdjacencyType&          adjacency,
                                           const std::vector<char>&      core,
                                           const std::vector<char>&      cell_has_core_nearby,
                                           const std::vector<LabelType>& core_label,
                                           const std::vector<LabelType>& cell_min_label,
                                           std::vector<LabelType>&       predictions) const {
    const DataType    radius_sq = options_.radius_ * options_.radius_;
    const auto        no_label  = std::numeric_limits<LabelType>::max();

    common::parallel_for_indices(grid.n_samples(), kMinParallelSamples, [&](const std::size_t sample_index) {
        if (core[sample_index]) {
            return;
        }
        const auto cell_index = grid.sample_cell()[sample_index];
        if (!cell_has_core_nearby[cell_index]) {
            return;
        }
        // every sample of the own cell is within the radius, so its smallest label is a valid choice
        auto best_label = cell_min_label[cell_index];
        if (best_label > static_cast<LabelType>(1)) {
            for (auto neighbour = adjacency.neighbour_start()[cell_index];
                 neighbour < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour) {
                const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
                if (cell_min_label[neighbour_cell] >= best_label) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start()[neighbour_cell];
                     neighbour_item < grid.cell_start()[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items()[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance(grid, sample_index, neighbour_index) < radius_sq) {
                        best_label = std::min(best_label, core_label[neighbour_index]);
                    }
                }
                if (best_label == static_cast<LabelType>(1)) {
                    break;
                }
            }
        }
        if (best_label != no_label) {
            predictions[sample_index] = best_label;
        }
    });
}

}  // namespace ffcl
