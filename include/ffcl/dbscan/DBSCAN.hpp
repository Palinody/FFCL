#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Views.hpp"

#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/search/buffer/Unsorted.hpp"

#include "ffcl/datastruct/bounds/Ball.hpp"

#include "ffcl/search/Search.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"

#include "ffcl/dbscan/GridDBSCAN.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

// DBSCAN over an indexer (a `KDTree`) or directly over a samples view. Up to `dbscan::kMaxGridFeatures`
// features the clustering runs on a sparse grid and the indexer is not needed; above that it runs on the tree.
template <typename Indexer>
class DBSCAN {
  public:
    using LabelType = typename Indexer::IndexType;
    using DataType  = typename Indexer::DataType;

    using SamplesViewType = typename Indexer::SamplesViewType;

    // the samples' static feature count, or `dynamic_extent`
    static constexpr std::size_t kNFeatures = static_n_features_v<SamplesViewType>;

    static_assert(size_index<LabelType>,
                  "DBSCAN: the indexer's index type must be std::size_t (it is also the label type, and the "
                  "samples-first entry point builds the indexer over a std::vector of it).");
    static_assert(floating_feature_value<DataType>,
                  "DBSCAN: the samples must be floating point (the radius is a real number and the grid assumes "
                  "Euclidean distances).");
    static_assert(floating_samples_view<SamplesViewType>,
                  "DBSCAN: the indexer's samples must be a samples view (rank-2 row-major std::mdspan).");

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
     * @brief Predicts the cluster label of every sample of a samples view.
     *
     * The same clustering as `predict(Indexer&&)`, but the indexer is built here and only when it is
     * needed: the grid path works on the samples directly, so a caller that has no other use for the
     * tree does not pay for building it. The tree is built for more than `kMaxGridFeatures` features
     * (decided at compile time for a static feature extent), for a radius of zero, and for a grid whose
     * keys would not fit in 64 bits.
     *
     * @param samples the samples, viewed with the indexer's samples view type
     * @param indexer_options options of the indexer built for the tree path
     * @return auto std::vector<LabelType> with one label per sample
     */
    auto predict(const SamplesViewType&           samples,
                 const typename Indexer::Options& indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    using NodePtr = typename Indexer::NodePtr;

    enum class SampleStatus : LabelType { noise = 0 };

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    // The dispatch: the grid path for up to `dbscan::kMaxGridFeatures` features and a non-zero radius,
    // nothing for anything else and for a grid whose keys would not fit in 64 bits, so the caller falls
    // back to the tree. A static feature extent above the limit discards the grid path at compile time.
    auto predict_grid(const SamplesViewType& samples) const -> std::optional<std::vector<LabelType>>;

    // The tree path: the three parallel phases when several threads are available, the frontier
    // expansion otherwise.
    auto predict_tree(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The original frontier expansion, kept as the general fallback for a single thread.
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
    // `squared_radius` is a double on purpose: the radius buffer of the single-threaded path compares the
    // squared distance against a double too, so both paths classify a sample exactly on the boundary the
    // same way.
    template <typename Query, typename Visitor>
    static bool visit_within_radius(const Indexer&  indexer,
                                    const NodePtr&  node,
                                    const Query&    query,
                                    const double&   squared_radius,
                                    Visitor&&       visitor);

    template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
    void predict_inner(NeighborsIndices&                neighbors_indices,
                       VisitedIndices&                  visited_indices,
                       Predictions&                     predictions,
                       const LabelType&                 cluster_label,
                       const LabelType&                 entry_point_index,
                       const search::Searcher<Indexer>& searcher) const;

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
auto DBSCAN<Indexer>::predict_grid(const SamplesViewType& samples) const -> std::optional<std::vector<LabelType>> {
    if constexpr (kNFeatures != dynamic_extent && kNFeatures > dbscan::kMaxGridFeatures) {
        // too many features for the grid, known at compile time: the grid is not even instantiated
        return std::nullopt;
    } else {
        auto grid_dbscan = dbscan::GridDBSCAN<LabelType, SamplesViewType>(options_.min_samples_, options_.radius_);
        if (!grid_dbscan.build(samples)) {
            return std::nullopt;
        }
        return grid_dbscan.predict();
    }
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(Indexer&& indexer) const {
    const auto searcher = search::Searcher(std::forward<Indexer>(indexer));

    if (searcher.n_samples() == 0) {
        return std::vector<LabelType>{};
    }
    // the indexer already holds the samples view, so the grid reads the same samples
    if (auto grid_predictions = predict_grid(searcher.samples())) {
        return std::move(*grid_predictions);
    }
    return predict_tree(searcher);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(const SamplesViewType&           samples,
                              const typename Indexer::Options& indexer_options) const -> std::vector<LabelType> {
    const std::size_t n_samples = ffcl::n_samples(samples);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    // Both paths below assume finite coordinates: the grid derives cell keys from them and the tree splits on
    // them. Reject non-finite samples once, here, so neither path has to.
    common::validate_finite_samples(samples);

    if (auto grid_predictions = predict_grid(samples)) {
        return std::move(*grid_predictions);
    }

    // The tree is only built here: the grid path above never touches it.
    auto indices = std::vector<LabelType>(n_samples);
    std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

    using IndicesType = typename Indexer::IndicesType;

    auto indexer = Indexer(IndicesType(indices), samples, indexer_options);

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
            auto ball_view = datastruct::bounds::Ball(searcher.features(entry_point_candidate_index), options_.radius_);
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
template <typename Query, typename Visitor>
bool DBSCAN<Indexer>::visit_within_radius(const Indexer& indexer,
                                          const NodePtr& node,
                                          const Query&   query,
                                          const double&  squared_radius,
                                          Visitor&&      visitor) {
    // every sample of the node is at least this far away: nothing of it is strictly within the radius
    if (!(static_cast<double>(datastruct::bounds::squared_min_distance(query, node->bound_)) < squared_radius)) {
        return false;
    }
    if (node->is_leaf()) {
        // The query and the rows share the samples view's feature extent: with a static one every distance is
        // the unrolled kernel of that count, with a run-time one the kernel is chosen per distance, as before.
        for (const auto index : node->indices_) {
            const auto squared_distance =
                common::math::heuristics::squared_auto_distance(query, indexer.features(static_cast<std::size_t>(index)));

            if (static_cast<double>(squared_distance) < squared_radius &&
                visitor(static_cast<std::size_t>(index))) {
                return true;
            }
        }
        return false;
    }
    // the child on the query's side of the cut first, so the visitors that stop early finish sooner
    const auto axis       = static_cast<std::size_t>(node->cut_axis_feature_index_);
    const auto split      = node->cut_value_;
    const bool go_left    = query[axis] < split;
    const auto near_child = go_left ? node->left_ : node->right_;
    const auto far_child  = go_left ? node->right_ : node->left_;

    return visit_within_radius(indexer, near_child, query, squared_radius, visitor) ||
           visit_within_radius(indexer, far_child, query, squared_radius, visitor);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_tree_phases(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    const std::size_t n_samples = searcher.n_samples();
    // the same expression the radius buffer builds, so both paths compare against the same value
    const double squared_radius =
        static_cast<double>(options_.radius_) * static_cast<double>(options_.radius_);
    const std::size_t core_threshold = options_.min_samples_ + 1;

    const auto& indexer = searcher.indexer();
    const auto  root    = indexer.root();

    // The samples are visited in tree order, leaf after leaf: consecutive queries are spatially close and
    // walk the same nodes, which stay in cache. No phase depends on the visiting order. Internal nodes own
    // no sample, so the order spans from the leftmost leaf's first index to the rightmost leaf's last one;
    // index order is the fallback when the leaves do not cover the samples contiguously.
    const auto tree_order = indexer.samples_in_tree_order();
    const auto sample_at  = [&tree_order](std::size_t order_index) {
        return tree_order.empty() ? order_index : static_cast<std::size_t>(tree_order[order_index]);
    };

    // --- phase 1: core samples ---------------------------------------------------------------------
    // Every sample counts its own neighbourhood and writes only its own flag. The walk stops as soon as
    // the sample is known to be core, so the rest of its neighbourhood is never looked at.
    auto core = std::vector<char>(n_samples, 0);

    common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto  sample_index = sample_at(order_index);
        std::size_t n_neighbours = 0;

        visit_within_radius(indexer,
                            root,
                            indexer.features(sample_index),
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
                            indexer.features(sample_index),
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
                            indexer.features(sample_index),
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
            auto ball_view = datastruct::bounds::Ball(searcher.features(neighbor_index), options_.radius_);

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

}  // namespace ffcl
