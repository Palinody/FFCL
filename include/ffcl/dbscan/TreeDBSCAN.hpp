#pragma once

// The tree strategy of DBSCAN: an indexer-backed clustering.
//
// Two algorithms share this class. The frontier expansion is the sequential one: it walks the samples in
// index order, opens a cluster at every unvisited core sample and grows it breadth-first. The three-phase
// variant does the same clustering in independent passes over the tree — mark the core samples, connect them
// with a lock-free union-find, then assign the labels — which is what pays off with several threads.
//
// Both only need the `radius_index` capability of <ffcl/search/Indexer.hpp>, so any structure that can answer
// a radius search runs them; nothing here knows what a KD-tree is.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"

#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"

#include "ffcl/dbscan/Options.hpp"

#include "ffcl/search/Indexer.hpp"

#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ffcl::dbscan {

// `Indexer` is the structure the samples are indexed by: a `KDTree`, or a `SparseGrid` at its own radius or a
// narrower one. It models `radius_index`.
template <radius_index Indexer>
class TreeDBSCAN {
  public:
    using IndexerType     = Indexer;
    using LabelType       = typename Indexer::IndexType;
    using DataType        = typename Indexer::DataType;
    using SamplesViewType = typename Indexer::SamplesViewType;
    using Options         = TreeOptions<DataType>;

    static_assert(size_index<LabelType>,
                  "TreeDBSCAN: the indexer's index type must be std::size_t (it is also the label type).");

    TreeDBSCAN() = default;

    explicit TreeDBSCAN(const Options& options);

    auto set_options(const Options& options) -> TreeDBSCAN&;

    // Labels every sample of an indexer that is already built. A tree must index every sample of its view.
    auto predict(const Indexer& indexer) const -> std::vector<LabelType>;

  private:
    enum class SampleStatus : LabelType { noise = 0 };

    // `radius()` derives the squared radius every distance test compares against, but `radius_` is a public
    // field and a caller may have set it directly, so the options are made consistent when they are applied.
    void derive_squared_radius();

    // Rejects a NaN, infinite or negative radius. A zero radius is valid: only coincident samples are
    // neighbours.
    void validate_radius() const;

    // The frontier expansion, for a single thread.
    auto predict_frontier(const Indexer& indexer) const -> std::vector<LabelType>;

    // The three parallel phases, for several threads.
    auto predict_phases(const Indexer& indexer) const -> std::vector<LabelType>;

    void predict_inner(std::vector<std::size_t>& neighbours,
                       std::unique_ptr<bool[]>&  visited,
                       std::vector<LabelType>&   predictions,
                       LabelType                 cluster_label,
                       LabelType                 entry_point_index,
                       const Indexer&            indexer) const;

    Options options_;
};

template <radius_index Indexer>
TreeDBSCAN<Indexer>::TreeDBSCAN(const Options& options)
  : options_{options} {
    derive_squared_radius();
}

template <radius_index Indexer>
auto TreeDBSCAN<Indexer>::set_options(const Options& options) -> TreeDBSCAN& {
    options_ = options;
    derive_squared_radius();
    return *this;
}

template <radius_index Indexer>
void TreeDBSCAN<Indexer>::derive_squared_radius() {
    options_.squared_radius_ = static_cast<double>(options_.radius_) * static_cast<double>(options_.radius_);
}

template <radius_index Indexer>
void TreeDBSCAN<Indexer>::validate_radius() const {
    if (!common::is_finite_value(options_.radius_) || options_.radius_ < static_cast<DataType>(0)) {
        throw std::invalid_argument(
            "FFCL: DBSCAN needs a finite, non-negative radius. Filter non-finite samples instead of widening the "
            "radius around them.");
    }
}

template <radius_index Indexer>
auto TreeDBSCAN<Indexer>::predict(const Indexer& indexer) const -> std::vector<LabelType> {
    validate_radius();

    if (indexer.n_samples() == 0) {
        return std::vector<LabelType>{};
    }
    // A tree built over a subset of its samples view leaves the other samples out of every neighbourhood, and
    // the phases walk its order as the list of samples to label, so such a tree is refused.
    if constexpr (requires { indexer.samples_in_tree_order(); }) {
        if (indexer.samples_in_tree_order().size() != indexer.n_samples()) {
            throw std::invalid_argument(
                "FFCL: DBSCAN needs a tree over every sample of its samples view, not over a subset of them.");
        }
    }
    // An index that answers a radius of its own only (a grid) cannot answer a wider one. It would refuse every
    // search, from inside the parallel phases too, so the radius is checked once here.
    if constexpr (requires { indexer.squared_radius(); }) {
        if (!(options_.squared_radius_ <= indexer.squared_radius())) {
            throw std::invalid_argument(
                "FFCL: DBSCAN over a grid needs a radius no wider than the one the grid was built with.");
        }
    }
    if (common::thread_count() > 1) {
        return predict_phases(indexer);
    }
    return predict_frontier(indexer);
}

template <radius_index Indexer>
auto TreeDBSCAN<Indexer>::predict_frontier(const Indexer& indexer) const -> std::vector<LabelType> {
    const std::size_t n_samples = indexer.n_samples();

    auto predictions = std::vector<LabelType>(n_samples);

    // the initial cluster counter, 0 being noise
    auto cluster_label = static_cast<LabelType>(SampleStatus::noise);

    // which samples have already been queued or processed
    auto visited = std::make_unique<bool[]>(n_samples);
    // the neighbourhood of the sample being expanded, reused across clusters
    auto neighbours = std::vector<std::size_t>{};

    for (std::size_t entry_point_index = 0; entry_point_index < n_samples; ++entry_point_index) {
        // process the current sample only if it's not visited
        if (visited[entry_point_index]) {
            continue;
        }
        visited[entry_point_index] = true;

        neighbours.clear();
        indexer.radius_search(entry_point_index, options_.squared_radius_, [&neighbours](std::size_t neighbour_index) {
            neighbours.push_back(neighbour_index);
            return false;
        });

        // if the nearby samples caught in the ball are dense enough
        if (neighbours.size() > options_.min_samples_) {
            // we get a new cluster
            ++cluster_label;
            // and assign the cluster label to the initial sample that formed a new cluster
            predictions[entry_point_index] = cluster_label;
            // Every sample joins the frontier at most once. The visited flag is set when a sample is
            // queued rather than when it is dequeued, so a sample reachable from many of its
            // neighbours is not queued again by each of them: the frontier stays the size of the
            // cluster instead of the number of its edges.
            for (const auto neighbour_index : neighbours) {
                visited[neighbour_index] = true;
            }
            predict_inner(neighbours,
                          visited,
                          predictions,
                          cluster_label,
                          static_cast<LabelType>(entry_point_index),
                          indexer);
        } else {
            predictions[entry_point_index] = static_cast<LabelType>(SampleStatus::noise);
        }
    }
    return predictions;
}

template <radius_index Indexer>
void TreeDBSCAN<Indexer>::predict_inner(std::vector<std::size_t>& neighbours,
                                        std::unique_ptr<bool[]>&  visited,
                                        std::vector<LabelType>&   predictions,
                                        const LabelType           cluster_label,
                                        const LabelType           entry_point_index,
                                        const Indexer&            indexer) const {
    // iterate over the samples that are assigned to the current cluster, appending the ones that are
    // discovered along the way
    for (std::size_t frontier_index = 0; frontier_index < neighbours.size(); ++frontier_index) {
        const auto neighbour_index = neighbours[frontier_index];

        // every sample in the frontier is queued but not queried yet, except the entry point, which
        // was queried to open this cluster
        if (neighbour_index != entry_point_index) {
            auto inner_neighbours = std::vector<std::size_t>{};
            indexer.radius_search(neighbour_index,
                                  options_.squared_radius_,
                                  [&inner_neighbours](std::size_t inner_index) {
                                      inner_neighbours.push_back(inner_index);
                                      return false;
                                  });

            if (inner_neighbours.size() > options_.min_samples_) {
                // queue each newly discovered neighbor exactly once
                for (const auto inner_index : inner_neighbours) {
                    if (!visited[inner_index]) {
                        visited[inner_index] = true;
                        neighbours.push_back(inner_index);

                    } else if (predictions[inner_index] == static_cast<LabelType>(SampleStatus::noise)) {
                        // A border point: already visited, found not to be core, and labelled noise before
                        // any cluster reached it. It belongs to this cluster, but it is not core, so it
                        // does not expand the frontier. "Noise" is provisional until every core point has
                        // been expanded.
                        predictions[inner_index] = cluster_label;
                    }
                }
            }
        }
        // assign neighbor_index to a cluster if its not already the case
        if (predictions[neighbour_index] == static_cast<LabelType>(SampleStatus::noise)) {
            predictions[neighbour_index] = cluster_label;
        }
    }
}

template <radius_index Indexer>
auto TreeDBSCAN<Indexer>::predict_phases(const Indexer& indexer) const -> std::vector<LabelType> {
    const std::size_t n_samples      = indexer.n_samples();
    const double      squared_radius = options_.squared_radius_;
    const std::size_t min_samples    = options_.min_samples_;
    const std::size_t min_parallel   = options_.min_parallel_samples_;

    // The samples are visited in tree order, leaf after leaf: consecutive queries are spatially close and
    // walk the same nodes, which stay in cache. No phase depends on the visiting order. A structure that
    // offers no tree order is visited in index order.
    auto tree_order = std::span<const LabelType>{};
    if constexpr (requires { indexer.samples_in_tree_order(); }) {
        tree_order = indexer.samples_in_tree_order();
    }
    const auto sample_at = [tree_order](const std::size_t order_index) {
        return tree_order.empty() ? order_index : static_cast<std::size_t>(tree_order[order_index]);
    };

    // --- phase 1: core samples ---------------------------------------------------------------------
    // Every sample counts its own neighbourhood and writes only its own flag. The walk stops as soon as
    // the sample is known to be core, so the rest of its neighbourhood is never looked at.
    auto core = std::vector<char>(n_samples, 0);

    common::parallel_for_indices(n_samples, min_parallel, [&](const std::size_t order_index) {
        const auto  sample_index = sample_at(order_index);
        std::size_t n_neighbours = 0;

        // `min_samples + 1` would wrap for the largest `min_samples`, so the count is compared as the rule says
        indexer.radius_search(sample_index, squared_radius, [&n_neighbours, min_samples](std::size_t) {
            return ++n_neighbours > min_samples;
        });

        core[sample_index] = n_neighbours > min_samples ? char{1} : char{0};
    });

    // --- phase 2: connectivity of the core samples --------------------------------------------------
    // Each core sample merges itself with the core samples of its neighbourhood. Only the neighbours with
    // a smaller index are merged, so every core pair is handled once. The union-find is lock free and
    // links the larger root under the smaller one, so a component's root is its smallest core sample.
    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_samples);

    common::parallel_for_indices(n_samples, min_parallel, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (!core[sample_index]) {
            return;
        }
        indexer.radius_search(sample_index, squared_radius, [&](const std::size_t neighbour_index) {
            if (neighbour_index < sample_index && core[neighbour_index]) {
                union_find.merge(static_cast<LabelType>(sample_index), static_cast<LabelType>(neighbour_index));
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
    common::parallel_for_indices(n_samples, min_parallel, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            const auto root_index = union_find.find(static_cast<LabelType>(sample_index));

            // The root already carries its label. Writing it again here would race with the reads of the other
            // core samples of the same component.
            if (root_index != sample_index) {
                predictions[sample_index] = predictions[root_index];
            }
        }
    });
    // A non-core sample belongs to the first cluster that reaches it. The frontier expands one cluster to
    // completion before starting the next, so that is the smallest label among its core neighbours; a
    // non-core sample without a core neighbour stays noise.
    common::parallel_for_indices(n_samples, min_parallel, [&](const std::size_t order_index) {
        const auto sample_index = sample_at(order_index);

        if (core[sample_index]) {
            return;
        }
        auto best_label = static_cast<LabelType>(SampleStatus::noise);

        indexer.radius_search(sample_index, squared_radius, [&](const std::size_t neighbour_index) {
            if (!core[neighbour_index]) {
                return false;
            }
            const auto neighbour_label = predictions[neighbour_index];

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

}  // namespace ffcl::dbscan
