#pragma once

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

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
    using NodePtr = typename Indexer::NodePtr;

    enum class SampleStatus : LabelType { noise = 0 };

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    // The dispatch: the grid path for up to `dbscan::kMaxGridFeatures` features and a non-zero radius,
    // nothing for anything else and for a grid whose keys would not fit in 64 bits, so the caller falls
    // back to the tree.
    auto predict_grid(SamplesIteratorType samples_range_first,
                      std::size_t        n_samples,
                      std::size_t        n_features) const -> std::optional<std::vector<LabelType>>;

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
    template <typename QueryIterator, typename Visitor>
    static bool visit_within_radius(const Indexer&       indexer,
                                    const NodePtr&       node,
                                    const QueryIterator& query_first,
                                    const QueryIterator& query_last,
                                    const double&        squared_radius,
                                    Visitor&&            visitor);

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
auto DBSCAN<Indexer>::predict_grid(const SamplesIteratorType samples_range_first,
                                   const std::size_t        n_samples,
                                   const std::size_t        n_features) const -> std::optional<std::vector<LabelType>> {
    auto grid_dbscan =
        dbscan::GridDBSCAN<LabelType, DataType, SamplesIteratorType>(options_.min_samples_, options_.radius_);
    if (!grid_dbscan.build(samples_range_first, n_samples, n_features)) {
        return std::nullopt;
    }
    return grid_dbscan.predict();
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(Indexer&& indexer) const {
    const auto searcher = search::Searcher(std::forward<Indexer>(indexer));

    const std::size_t n_samples  = searcher.n_samples();
    const std::size_t n_features = searcher.n_features();

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    // The indexer already holds the flat sample array, so the grid only needs its first element.
    if (auto grid_predictions = predict_grid(searcher.features_range_first(0), n_samples, n_features)) {
        return std::move(*grid_predictions);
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

    // Both paths below assume finite coordinates: the grid derives cell keys from them and the tree
    // splits on them. Reject non-finite samples once, here, so neither path has to.
    common::validate_finite_samples(samples_range_first, samples_range_last);

    if (auto grid_predictions = predict_grid(samples_range_first, n_samples, n_features)) {
        return std::move(*grid_predictions);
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
                                          const double&        squared_radius,
                                          Visitor&&            visitor) {
    // every sample of the node is at least this far away: nothing of it is strictly within the radius
    if (!(static_cast<double>(datastruct::bounds::squared_min_distance(query_first, query_last, node->bound_)) <
          squared_radius)) {
        return false;
    }
    if (node->is_leaf()) {
        const auto n_features = indexer.n_features();

        for (auto index_it = node->indices_range_.first(); index_it != node->indices_range_.last(); ++index_it) {
            const auto sample_first = indexer.begin() + static_cast<std::ptrdiff_t>(*index_it * n_features);

            const auto squared_distance = common::math::heuristics::squared_auto_distance(
                query_first, query_last, sample_first, sample_first + n_features);

            if (static_cast<double>(squared_distance) < squared_radius &&
                visitor(static_cast<std::size_t>(*index_it))) {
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
    // the same expression the radius buffer builds, so both paths compare against the same value
    const double squared_radius =
        static_cast<double>(options_.radius_) * static_cast<double>(options_.radius_);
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

}  // namespace ffcl
