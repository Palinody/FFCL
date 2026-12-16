#pragma once

// The indexer-backed DBSCAN path.
//
// It needs only the `radius_index` capability (`range_search` plus the sample range), so it runs over a
// tree, a grid, or any other structure that models it. Two algorithms live here: the sequential frontier
// expansion, and the same clustering in three independent phases for several threads. The phases do a
// little more distance work than the frontier, so they only pay off with several threads.

#include "ffcl/common/IteratorRange.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/vector/SmallVector.hpp"

#include "ffcl/dbscan/Options.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::dbscan {

template <typename Indexer>
class TreeDBSCAN {
  public:
    using IndexerType         = Indexer;
    using LabelType           = typename Indexer::IndexType;
    using DataType            = typename Indexer::DataType;
    using SamplesIteratorType = typename Indexer::SamplesIteratorType;
    using Options             = dbscan::Options<DataType>;

    static_assert(common::is_radius_index_v<Indexer>,
                  "Indexer must provide n_samples(), n_features(), features_range_first()/last() and "
                  "range_search(query_first, query_last, radius, output)");
    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");
    static_assert(common::is_random_access_iterator_v<SamplesIteratorType>,
                  "SamplesIteratorType must be a random access iterator");

    TreeDBSCAN() = default;

    TreeDBSCAN(const Options& options);

    TreeDBSCAN(const TreeDBSCAN&) = delete;

    TreeDBSCAN<Indexer>& set_options(const Options& options);

    auto options() const -> const Options&;

    // Every overload throws `std::invalid_argument` when the radius is negative or non-finite, or, over a grid
    // index, when it is set and differs from the radius the grid was built with (an unset one adopts it).
    //
    // Clusters the samples the index covers. Labels are indexed by sample index over the whole dataset;
    // the samples the index does not cover stay noise. The result has one label per indexed sample, in
    // ascending sample index.
    auto predict(const Indexer& indexer) const -> std::vector<LabelType>;

    // The same clustering over an explicit subset of the dataset, in ascending sample index. An empty
    // subset means every sample.
    auto predict(const Indexer& indexer, const std::vector<std::size_t>& subset) const -> std::vector<LabelType>;

    // Builds the indexer from the samples and clusters them.
    auto predict(SamplesIteratorType              samples_range_first,
                 SamplesIteratorType              samples_range_last,
                 std::size_t                      n_features,
                 const typename Indexer::Options& indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    // A neighbourhood that fits in this many slots never allocates. Most neighbourhoods do, so the
    // scratch buffers below stay on the stack for the common case.
    static constexpr std::size_t kInlineNeighbors = 16;

    // Throws `std::invalid_argument` when the radius is negative, or non-finite for a floating-point
    // feature type.
    void validate_options() const;

    // The radius the queries are made with. A grid index answers only the radius its cells were sized for,
    // so an unset radius adopts the index's own and a different one is rejected with
    // `std::invalid_argument`, as `GridDBSCAN` does. Any other index takes the options' radius.
    auto query_radius(const Indexer& indexer) const -> DataType;

    enum class SampleStatus : LabelType { noise = 0 };

    // The original frontier expansion, kept as the general fallback for a single thread. Labels are
    // indexed by sample index, over the whole dataset; the samples outside `subset` stay noise.
    auto predict_frontier(const Indexer& indexer, const std::vector<std::size_t>& subset, DataType radius) const
        -> std::vector<LabelType>;

    // The same clustering as `predict_frontier`, in three independent phases over the index: mark the
    // core samples, connect the core samples with a lock-free union-find, then assign the labels.
    auto predict_phases(const Indexer& indexer, const std::vector<std::size_t>& subset, DataType radius) const
        -> std::vector<LabelType>;

    template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
    void predict_inner(const Indexer&    indexer,
                       NeighborsIndices& neighbors_indices,
                       VisitedIndices&   visited_indices,
                       Predictions&      predictions,
                       const LabelType&  cluster_label,
                       const LabelType&  entry_point_index,
                       DataType          radius) const;

    Options options_;
};

template <typename Indexer>
TreeDBSCAN<Indexer>::TreeDBSCAN(const Options& options)
  : options_{options} {}

template <typename Indexer>
TreeDBSCAN<Indexer>& TreeDBSCAN<Indexer>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::options() const -> const Options& {
    return options_;
}

template <typename Indexer>
void TreeDBSCAN<Indexer>::validate_options() const {
    if constexpr (std::is_floating_point_v<DataType>) {
        if (!common::is_finite_value(options_.radius_)) {
            throw std::invalid_argument("FFCL: DBSCAN needs a finite radius >= 0.");
        }
    }
    if constexpr (std::is_signed_v<DataType>) {
        if (options_.radius_ < static_cast<DataType>(0)) {
            throw std::invalid_argument("FFCL: DBSCAN needs a finite radius >= 0.");
        }
    }
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::query_radius(const Indexer& indexer) const -> DataType {
    if constexpr (common::is_grid_index_v<Indexer>) {
        if (!options_.radius_is_set_) {
            return indexer.radius();
        }
        if (options_.radius_ < indexer.radius() || indexer.radius() < options_.radius_) {
            throw std::invalid_argument("FFCL: the DBSCAN radius must equal the radius the grid index was built with.");
        }
    } else {
        common::ignore_parameters(indexer);
    }
    return options_.radius_;
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::predict(const Indexer& indexer) const -> std::vector<LabelType> {
    validate_options();

    const std::size_t n_samples = indexer.n_samples();
    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
    // The samples the index covers, in the order its leaves visit them: all of them, a subset, or none. An
    // index that does not report a tree order covers the whole dataset and is walked in index order.
    const auto indexed_samples = [&] {
        if constexpr (common::has_samples_in_tree_order_v<Indexer>) {
            return indexer.samples_in_tree_order();
        } else {
            return common::IteratorRange<typename std::vector<std::size_t>::const_iterator>{};
        }
    }();
    const std::size_t n_indexed = common::has_samples_in_tree_order_v<Indexer> ? indexed_samples.size() : n_samples;

    if (n_indexed == 0) {
        return std::vector<LabelType>{};
    }
    if (n_indexed < n_samples) {
        auto subset = std::vector<std::size_t>(indexed_samples.begin(), indexed_samples.end());
        std::sort(subset.begin(), subset.end());
        return predict(indexer, subset);
    }
    return predict(indexer, {});
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::predict(const Indexer& indexer, const std::vector<std::size_t>& subset) const
    -> std::vector<LabelType> {
    validate_options();

    const auto radius = query_radius(indexer);

    auto predictions = common::thread_count() > 1 ? predict_phases(indexer, subset, radius)
                                                  : predict_frontier(indexer, subset, radius);

    if (subset.empty()) {
        return predictions;
    }
    // one label per indexed sample, in ascending sample index
    auto subset_predictions = std::vector<LabelType>(subset.size());
    for (std::size_t subset_index = 0; subset_index < subset.size(); ++subset_index) {
        subset_predictions[subset_index] = predictions[subset[subset_index]];
    }
    return subset_predictions;
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::predict(const SamplesIteratorType        samples_range_first,
                                  const SamplesIteratorType        samples_range_last,
                                  const std::size_t                n_features,
                                  const typename Indexer::Options& indexer_options) const -> std::vector<LabelType> {
    validate_options();

    const std::size_t n_samples = common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
#if FFCL_VALIDATE_INPUT == 1
    // Both algorithms below assume finite coordinates: the tree splits on them.
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif
    if constexpr (common::is_tree_index_v<Indexer>) {
        auto indices = std::vector<LabelType>(n_samples);
        std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

        const auto indexer = Indexer(indices.begin(),
                                     indices.end(),
                                     samples_range_first,
                                     samples_range_last,
                                     n_features,
                                     indexer_options);

        return predict(indexer);
    } else if constexpr (common::is_grid_index_v<Indexer>) {
        // the grid is sized for the DBSCAN radius unless the caller gave the index its own
        auto grid_options = indexer_options;
        if (!grid_options.radius_is_set_ && options_.radius_is_set_) {
            grid_options.radius(options_.radius_);
        }
        const auto indexer = Indexer(samples_range_first, samples_range_last, n_features, grid_options);

        return predict(indexer);
    } else {
        const auto indexer = Indexer(samples_range_first, samples_range_last, n_features, indexer_options);

        return predict(indexer);
    }
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::predict_frontier(const Indexer&                  indexer,
                                           const std::vector<std::size_t>& subset,
                                           const DataType                  radius) const -> std::vector<LabelType> {
    // the size of the whole sample array: the labels and flags are addressed by sample index
    const std::size_t n_samples = indexer.n_samples();
    // the samples to cluster, in ascending index order: all of them, or the indexed subset
    const std::size_t n_indexed  = subset.empty() ? n_samples : subset.size();
    const auto        indexed_at = [&subset](std::size_t indexed_index) {
        return subset.empty() ? indexed_index : subset[indexed_index];
    };

    // vector keeping track of the cluster label for each index specified by the global index range
    auto predictions = std::vector<LabelType>(n_samples);

    // initialize the initial cluster counter that's in [0, n_samples)
    auto cluster_label = static_cast<LabelType>(SampleStatus::noise);

    // boolean buffer that keep tracks of the samples that have been already visited
    auto visited_indices = std::make_unique<bool[]>(n_samples);

    // entry_point_candidate_index is the first sample index that is a candidate to initiate a cluster
    for (std::size_t indexed_index = 0; indexed_index < n_indexed; ++indexed_index) {
        const auto entry_point_candidate_index = indexed_at(indexed_index);
        // process the current sample only if it's not visited
        if (!visited_indices[entry_point_candidate_index]) {
            // mark the current sample index as visited
            visited_indices[entry_point_candidate_index] = true;

            auto neighbors_indices = datastruct::SmallVector<LabelType, kInlineNeighbors>{};
            indexer.range_search(indexer.features_range_first(entry_point_candidate_index),
                                 indexer.features_range_last(entry_point_candidate_index),
                                 radius,
                                 [&neighbors_indices](const LabelType& neighbor_index) {
                                     neighbors_indices.push_back(neighbor_index);
                                     return false;
                                 });
            // if the nearby samples caught in the ball are dense enough
            if (neighbors_indices.size() > options_.min_samples_) {
                // we get a new cluster
                ++cluster_label;
                // and assign the cluster label to the initial sample that formed a new cluster
                predictions[entry_point_candidate_index] = cluster_label;
                // Every sample joins the frontier at most once. The visited flag is set when a sample is
                // queued rather than when it is dequeued, so a sample reachable from many of its
                // neighbours is not queued again by each of them: the frontier stays the size of the
                // cluster instead of the number of its edges.
                for (const auto& neighbor_index : neighbors_indices) {
                    visited_indices[neighbor_index] = true;
                }
                // neighbors_indices will be populated with all the nearby samples that satisfy the density criterion
                predict_inner(indexer,
                              neighbors_indices,
                              visited_indices,
                              predictions,
                              cluster_label,
                              static_cast<LabelType>(entry_point_candidate_index),
                              radius);
            } else {
                predictions[entry_point_candidate_index] = static_cast<LabelType>(SampleStatus::noise);
            }
        }
    }
    return predictions;
}

template <typename Indexer>
auto TreeDBSCAN<Indexer>::predict_phases(const Indexer&                  indexer,
                                         const std::vector<std::size_t>& subset,
                                         const DataType                  radius) const -> std::vector<LabelType> {
    // the size of the whole sample array: the flags and labels are addressed by sample index
    const std::size_t n_samples = indexer.n_samples();
    // the samples to cluster, in ascending index order: all of them, or the indexed subset
    const std::size_t n_indexed  = subset.empty() ? n_samples : subset.size();
    const auto        indexed_at = [&subset](std::size_t indexed_index) {
        return subset.empty() ? indexed_index : subset[indexed_index];
    };
    // `min_samples + 1` would wrap to 0 for the largest `min_samples` and make every sample core, so the count is
    // compared with `min_samples` itself, as the rule is written everywhere else
    const std::size_t min_samples = options_.min_samples_;

    // The samples are visited in tree order, leaf after leaf: consecutive queries are spatially close and
    // walk the same nodes, which stay in cache. No phase depends on the visiting order. An index that
    // does not report a tree order is walked in index order.
    const auto tree_order = [&] {
        if constexpr (common::has_samples_in_tree_order_v<Indexer>) {
            return indexer.samples_in_tree_order();
        } else {
            return common::IteratorRange<typename std::vector<std::size_t>::const_iterator>{};
        }
    }();
    const auto sample_at = [&tree_order, &indexed_at](std::size_t order_index) {
        return tree_order.empty() ? indexed_at(order_index) : static_cast<std::size_t>(tree_order[order_index]);
    };

    // --- phase 1: core samples ---------------------------------------------------------------------
    // Every sample counts its own neighbourhood and writes only its own flag. The walk stops as soon as
    // the sample is known to be core, so the rest of its neighbourhood is never looked at.
    auto core = std::vector<char>(n_samples, 0);

    common::parallel_for_indices(n_indexed, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto  sample_index = sample_at(order_index);
        std::size_t n_neighbours = 0;

        indexer.range_search(indexer.features_range_first(sample_index),
                             indexer.features_range_last(sample_index),
                             radius,
                             [&n_neighbours, min_samples](const LabelType&) { return ++n_neighbours > min_samples; });

        core[sample_index] = n_neighbours > min_samples ? char{1} : char{0};
    });

    // --- phase 2: connectivity of the core samples --------------------------------------------------
    // Each core sample merges itself with the core samples of its neighbourhood. Only the neighbours with
    // a smaller index are merged, so every core pair is handled once. The union-find is lock free and
    // links the larger root under the smaller one, so a component's root is its smallest core sample.
    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_samples);

    common::parallel_for_indices(n_indexed, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (!core[sample_index]) {
            return;
        }
        indexer.range_search(indexer.features_range_first(sample_index),
                             indexer.features_range_last(sample_index),
                             radius,
                             [&](const LabelType& neighbour_index) {
                                 const auto neighbour_sample_index = static_cast<std::size_t>(neighbour_index);

                                 if (neighbour_sample_index < sample_index && core[neighbour_sample_index]) {
                                     union_find.merge(static_cast<LabelType>(sample_index),
                                                      static_cast<LabelType>(neighbour_sample_index));
                                 }
                                 return false;
                             });
    });

    // --- phase 3: labels ---------------------------------------------------------------------------
    // A component's root is its smallest core sample index, so numbering the roots in index order is
    // exactly the order in which the sequential frontier expansion discovers the clusters.
    auto      predictions = std::vector<LabelType>(n_samples, static_cast<LabelType>(SampleStatus::noise));
    LabelType next_label  = 0;

    for (std::size_t indexed_index = 0; indexed_index < n_indexed; ++indexed_index) {
        const auto sample_index = indexed_at(indexed_index);

        if (core[sample_index] &&
            union_find.find(static_cast<LabelType>(sample_index)) == static_cast<LabelType>(sample_index)) {
            predictions[sample_index] = ++next_label;
        }
    }
    // A core sample takes its component's label, which the root already carries. The roots are not
    // written again: another thread reads a root's label while copying it, and rewriting it, even with
    // the same value, was a data race (ThreadSanitizer).
    common::parallel_for_indices(n_indexed, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            const auto component_root = static_cast<std::size_t>(union_find.find(static_cast<LabelType>(sample_index)));

            if (component_root != sample_index) {
                predictions[sample_index] = predictions[component_root];
            }
        }
    });
    // A non-core sample belongs to the first cluster that reaches it. The frontier expands one cluster to
    // completion before starting the next, so that is the smallest label among its core neighbours; a
    // non-core sample without a core neighbour stays noise.
    common::parallel_for_indices(n_indexed, kMinParallelSamples, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            return;
        }
        auto best_label = static_cast<LabelType>(SampleStatus::noise);

        indexer.range_search(
            indexer.features_range_first(sample_index),
            indexer.features_range_last(sample_index),
            radius,
            [&](const LabelType& neighbour_index) {
                const auto neighbour_sample_index = static_cast<std::size_t>(neighbour_index);

                if (!core[neighbour_sample_index]) {
                    return false;
                }
                const auto neighbour_label = predictions[neighbour_sample_index];

                if (best_label == static_cast<LabelType>(SampleStatus::noise) || neighbour_label < best_label) {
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
void TreeDBSCAN<Indexer>::predict_inner(const Indexer&    indexer,
                                        NeighborsIndices& neighbors_indices,
                                        VisitedIndices&   visited_indices,
                                        Predictions&      predictions,
                                        const LabelType&  cluster_label,
                                        const LabelType&  entry_point_index,
                                        const DataType    radius) const {
    static_assert(
        std::is_same_v<decltype(std::declval<NeighborsIndices&>().push_back(std::declval<LabelType>())), void>,
        "NeighborsIndices must be a growable sequence of sample indices");
    static_assert(std::is_same_v<decltype(std::declval<VisitedIndices&>()[std::size_t{}]), bool&>,
                  "VisitedIndices must be indexed by sample index");
    static_assert(std::is_same_v<decltype(std::declval<Predictions&>()[std::size_t{}]), LabelType&>,
                  "Predictions must be indexed by sample index");
    // iterate over the samples that are assigned to the current cluster, appending the ones that are
    // discovered along the way
    auto inner_neighbors_indices = datastruct::SmallVector<LabelType, kInlineNeighbors>{};

    for (std::size_t cluster_sample_index = 0; cluster_sample_index < neighbors_indices.size();
         ++cluster_sample_index) {
        const auto neighbor_index = neighbors_indices[cluster_sample_index];

        // every sample in the frontier is queued but not queried yet, except the entry point, which
        // was queried to open this cluster
        if (neighbor_index != entry_point_index) {
            inner_neighbors_indices.clear();
            indexer.range_search(indexer.features_range_first(neighbor_index),
                                 indexer.features_range_last(neighbor_index),
                                 radius,
                                 [&inner_neighbors_indices](const LabelType& inner_neighbor_index) {
                                     inner_neighbors_indices.push_back(inner_neighbor_index);
                                     return false;
                                 });

            if (inner_neighbors_indices.size() > options_.min_samples_) {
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

}  // namespace ffcl::dbscan
