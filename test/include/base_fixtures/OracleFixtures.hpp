#pragma once

// Brute-force oracles and deterministic random datasets for the property tests.
//
// Everything here is written without the library on purpose: it is what the library's accelerated
// paths (tree pruning, grid cells, dual-tree traversal, bound-based KMeans) are checked against.
//
// The datasets are drawn on a lattice: every coordinate is an integer multiple of 1/16 (or an integer
// for integral feature types). Differences, squares and sums of up to a few thousand such values are
// then exact in `float`, with or without FMA contraction, so a squared distance computed by the library
// and by the oracle are the same number. A test can compare them with `==` and choose a radius whose
// square no lattice distance can equal, which removes every "eps +- 1 ulp" ambiguity from DBSCAN and
// radius search. The raw `std::mt19937` output is fully specified by the standard, so the datasets are
// the same with libstdc++ and libc++.

#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/prctl.h>
#endif

namespace ffcl::oracle {

// `n_samples * n_features` coordinates, each `lattice_step * k` for k in [0, n_cells).
template <typename T>
auto lattice_samples(std::size_t n_samples, std::size_t n_features, std::uint32_t seed, std::uint32_t n_cells = 128)
    -> std::vector<T> {
    auto engine = std::mt19937{seed};
    auto data   = std::vector<T>(n_samples * n_features);

    for (auto& value : data) {
        const auto cell = static_cast<std::uint32_t>(engine() % n_cells);

        if constexpr (std::is_floating_point_v<T>) {
            value = static_cast<T>(cell) / T{16};
        } else {
            value = static_cast<T>(cell);
        }
    }
    return data;
}

// `n_blobs` blobs of `blob_size` samples, centred `spacing` apart on the first axis, each sample within
// `spread` of its centre on every axis. No two samples coincide: the first feature of the j-th sample of
// a blob is j * spread / blob_size, the others are drawn on a 1/16 lattice. Samples are interleaved
// (sample i belongs to blob i % n_blobs) so that no algorithm can rely on the input order. `blob_of[i]`
// is the ground truth.
template <typename T>
struct Blobs {
    std::vector<T>           data;
    std::vector<std::size_t> blob_of;
};

template <typename T>
auto make_blobs(const std::vector<std::size_t>& blob_sizes,
                std::size_t                     n_features,
                std::uint32_t                   seed,
                double                          spacing = 100.0,
                double                          spread  = 1.0) -> Blobs<T> {
    auto engine = std::mt19937{seed};
    auto blobs  = Blobs<T>{};

    const auto n_blobs     = blob_sizes.size();
    auto       next_sample = std::vector<std::size_t>(n_blobs, 0);
    auto       remaining   = std::accumulate(blob_sizes.begin(), blob_sizes.end(), std::size_t{0});

    for (std::size_t round = 0; remaining > 0; ++round) {
        const auto blob = round % n_blobs;
        if (next_sample[blob] == blob_sizes[blob]) {
            continue;
        }
        const auto rank = next_sample[blob]++;
        --remaining;

        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            const auto offset = feature_index == 0
                                    ? static_cast<double>(rank) * spread / static_cast<double>(blob_sizes[blob])
                                    : static_cast<double>(engine() % 16) * spread / 16.0;
            const auto centre = feature_index == 0 ? static_cast<double>(blob) * spacing : 0.0;

            blobs.data.push_back(static_cast<T>(centre + offset));
        }
        blobs.blob_of.push_back(blob);
    }
    return blobs;
}

// The ranking metric the library uses for each feature type (see the README): the squared Euclidean
// distance for floating point features, the squared Manhattan distance for integral ones. Computed in
// double so the oracle never rounds differently from the exact value.
template <typename T>
auto squared_distance_to(const T* query, const std::vector<T>& data, std::size_t n_features, std::size_t index)
    -> double {
    auto sum = 0.0;

    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        const auto difference =
            static_cast<double>(query[feature_index]) - static_cast<double>(data[index * n_features + feature_index]);

        if constexpr (std::is_floating_point_v<T>) {
            sum += difference * difference;
        } else {
            sum += std::abs(difference);
        }
    }
    if constexpr (std::is_floating_point_v<T>) {
        return sum;
    } else {
        return sum * sum;
    }
}

template <typename T>
auto squared_distance(const std::vector<T>& data, std::size_t n_features, std::size_t left, std::size_t right)
    -> double {
    return squared_distance_to(data.data() + left * n_features, data, n_features, right);
}

template <typename T>
auto distance(const std::vector<T>& data, std::size_t n_features, std::size_t left, std::size_t right) -> double {
    return std::sqrt(squared_distance(data, n_features, left, right));
}

// The squared distances of the `k` nearest samples of `query` among the first `n_samples` samples of
// `data`, ascending. A query that is itself a sample counts itself, at distance zero.
template <typename T>
auto knn_squared_distances_to(const T*              query,
                              const std::vector<T>& data,
                              std::size_t           n_features,
                              std::size_t           n_samples,
                              std::size_t           k) -> std::vector<double> {
    auto distances = std::vector<double>(n_samples);
    for (std::size_t index = 0; index < n_samples; ++index) {
        distances[index] = squared_distance_to(query, data, n_features, index);
    }
    std::sort(distances.begin(), distances.end());
    distances.resize(std::min(k, n_samples));

    return distances;
}

template <typename T>
auto knn_squared_distances(const std::vector<T>& data, std::size_t n_features, std::size_t query, std::size_t k)
    -> std::vector<double> {
    return knn_squared_distances_to(data.data() + query * n_features, data, n_features, data.size() / n_features, k);
}

// Every sample among the first `n_samples` strictly within `radius` of `query`, ascending by index.
template <typename T>
auto radius_neighbours_of(const T*              query,
                          const std::vector<T>& data,
                          std::size_t           n_features,
                          std::size_t           n_samples,
                          double                radius) -> std::vector<std::size_t> {
    auto neighbours = std::vector<std::size_t>{};
    for (std::size_t index = 0; index < n_samples; ++index) {
        if (squared_distance_to(query, data, n_features, index) < radius * radius) {
            neighbours.push_back(index);
        }
    }
    return neighbours;
}

template <typename T>
auto radius_neighbours(const std::vector<T>& data, std::size_t n_features, std::size_t query, double radius)
    -> std::vector<std::size_t> {
    return radius_neighbours_of(data.data() + query * n_features, data, n_features, data.size() / n_features, radius);
}

// DBSCAN without any acceleration, with the library's conventions: a sample is core when strictly more
// than `min_samples` samples (itself included) lie strictly within `radius`; clusters are numbered from 1
// in the order of their smallest core sample; a border sample joins the smallest-numbered cluster among
// its core neighbours; everything else is noise (0).
template <typename T>
auto dbscan(const std::vector<T>& data, std::size_t n_features, double radius, std::size_t min_samples)
    -> std::vector<std::size_t> {
    const auto n_samples = data.size() / n_features;

    auto neighbours = std::vector<std::vector<std::size_t>>(n_samples);
    for (std::size_t index = 0; index < n_samples; ++index) {
        neighbours[index] = radius_neighbours(data, n_features, index, radius);
    }
    auto is_core = std::vector<bool>(n_samples);
    for (std::size_t index = 0; index < n_samples; ++index) {
        is_core[index] = neighbours[index].size() > min_samples;
    }
    auto labels = std::vector<std::size_t>(n_samples, 0);
    auto next   = std::size_t{0};

    for (std::size_t seed = 0; seed < n_samples; ++seed) {
        if (!is_core[seed] || labels[seed] != 0) {
            continue;
        }
        labels[seed]  = ++next;
        auto frontier = std::vector<std::size_t>{seed};

        while (!frontier.empty()) {
            const auto current = frontier.back();
            frontier.pop_back();

            for (const auto neighbour : neighbours[current]) {
                if (is_core[neighbour] && labels[neighbour] == 0) {
                    labels[neighbour] = next;
                    frontier.push_back(neighbour);
                }
            }
        }
    }
    for (std::size_t index = 0; index < n_samples; ++index) {
        if (is_core[index]) {
            continue;
        }
        for (const auto neighbour : neighbours[index]) {
            if (is_core[neighbour] && (labels[index] == 0 || labels[neighbour] < labels[index])) {
                labels[index] = labels[neighbour];
            }
        }
    }
    return labels;
}

// The core distance of every sample: the distance to its k-th nearest sample, itself included, so that
// k = 1 gives zero (the library's convention, see the README).
template <typename T>
auto core_distances(const std::vector<T>& data, std::size_t n_features, std::size_t k) -> std::vector<double> {
    const auto n_samples = data.size() / n_features;

    auto cores = std::vector<double>(n_samples, 0.0);
    for (std::size_t index = 0; index < n_samples; ++index) {
        const auto squared = knn_squared_distances(data, n_features, index, std::max<std::size_t>(k, 1));
        cores[index]       = std::sqrt(squared.back());
    }
    return cores;
}

// The total weight of a minimum spanning tree over the mutual reachability distance
// max(core(a), core(b), d(a, b)), by Prim's algorithm on the complete graph.
template <typename T>
auto mutual_reachability_mst_weight(const std::vector<T>& data, std::size_t n_features, std::size_t k) -> double {
    const auto n_samples = data.size() / n_features;

    if (n_samples < 2) {
        return 0.0;
    }
    const auto cores = core_distances(data, n_features, k);

    const auto weight = [&](std::size_t left, std::size_t right) {
        return std::max({cores[left], cores[right], distance(data, n_features, left, right)});
    };
    auto in_tree = std::vector<bool>(n_samples, false);
    auto best    = std::vector<double>(n_samples, std::numeric_limits<double>::infinity());
    auto total   = 0.0;

    best[0] = 0.0;
    for (std::size_t step = 0; step < n_samples; ++step) {
        auto next = n_samples;
        for (std::size_t index = 0; index < n_samples; ++index) {
            if (!in_tree[index] && (next == n_samples || best[index] < best[next])) {
                next = index;
            }
        }
        in_tree[next] = true;
        total += best[next];

        for (std::size_t index = 0; index < n_samples; ++index) {
            if (!in_tree[index]) {
                best[index] = std::min(best[index], weight(next, index));
            }
        }
    }
    return total;
}

// Whether `edges` is a spanning tree of `n_samples` vertices: n - 1 edges, no self loop, no cycle.
template <typename Edges>
auto is_spanning_tree(const Edges& edges, std::size_t n_samples) -> bool {
    if (n_samples == 0) {
        return edges.empty();
    }
    if (edges.size() != n_samples - 1) {
        return false;
    }
    auto parent = std::vector<std::size_t>(n_samples);
    std::iota(parent.begin(), parent.end(), std::size_t{0});

    const auto find = [&parent](std::size_t index) {
        while (parent[index] != index) {
            index = parent[index] = parent[parent[index]];
        }
        return index;
    };
    for (const auto& edge : edges) {
        const auto left  = static_cast<std::size_t>(std::get<0>(edge));
        const auto right = static_cast<std::size_t>(std::get<1>(edge));

        if (left >= n_samples || right >= n_samples) {
            return false;
        }
        const auto left_root  = find(left);
        const auto right_root = find(right);

        if (left_root == right_root) {
            return false;
        }
        parent[left_root] = right_root;
    }
    return true;
}

template <typename Edges>
auto total_weight(const Edges& edges) -> double {
    auto total = 0.0;
    for (const auto& edge : edges) {
        total += static_cast<double>(std::get<2>(edge));
    }
    return total;
}

// Sum over the samples of the distance to the nearest of `medoids`: the KMedoids loss.
template <typename T>
auto total_deviation(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& medoids)
    -> double {
    const auto n_samples = data.size() / n_features;

    auto total = 0.0;
    for (std::size_t index = 0; index < n_samples; ++index) {
        auto nearest = std::numeric_limits<double>::infinity();
        for (const auto medoid : medoids) {
            nearest = std::min(nearest, distance(data, n_features, index, medoid));
        }
        total += nearest;
    }
    return total;
}

// Two labellings group the samples the same way, whatever the label values.
template <typename Left, typename Right>
auto same_partition(const std::vector<Left>& left, const std::vector<Right>& right) -> bool {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t i = 0; i < left.size(); ++i) {
        for (std::size_t j = i + 1; j < left.size(); ++j) {
            if ((left[i] == left[j]) != (right[i] == right[j])) {
                return false;
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
//  KD-tree configurations
// ------------------------------------------------------------------------------------------------

enum class AxisPolicy { highest_variance, maximum_spread, cycle_through_axes };
enum class SplitPolicy { quickselect_median, midpoint };

inline auto to_string(AxisPolicy axis) -> std::string {
    switch (axis) {
    case AxisPolicy::highest_variance:
        return "HighestVarianceBuild";
    case AxisPolicy::maximum_spread:
        return "MaximumSpreadBuild";
    default:
        return "CycleThroughAxesBuild";
    }
}

inline auto to_string(SplitPolicy split) -> std::string {
    return split == SplitPolicy::midpoint ? "MidpointRange" : "QuickselectMedianRange";
}

inline constexpr AxisPolicy  kAxisPolicies[]  = {AxisPolicy::highest_variance,
                                                 AxisPolicy::maximum_spread,
                                                 AxisPolicy::cycle_through_axes};
inline constexpr SplitPolicy kSplitPolicies[] = {SplitPolicy::quickselect_median, SplitPolicy::midpoint};

template <typename T>
using TreeType = datastruct::KDTree<std::vector<std::size_t>::iterator, typename std::vector<T>::iterator>;

// The options of a tree with the given policies. An empty `feature_mask` means every feature.
template <typename T>
auto tree_options(AxisPolicy                      axis,
                  SplitPolicy                     split,
                  std::size_t                     bucket_size,
                  std::size_t                     max_depth    = std::numeric_limits<std::size_t>::max(),
                  const std::vector<std::size_t>& feature_mask = {}) -> typename TreeType<T>::Options {
    using IndicesIterator = std::vector<std::size_t>::iterator;
    using SamplesIterator = typename std::vector<T>::iterator;

    namespace policy = datastruct::kdtree::policy;

    auto options = typename TreeType<T>::Options().bucket_size(bucket_size).max_depth(max_depth);

    switch (axis) {
    case AxisPolicy::highest_variance:
        options.axis_selection_policy(
            policy::HighestVarianceBuild<IndicesIterator, SamplesIterator>().feature_mask(feature_mask));
        break;
    case AxisPolicy::maximum_spread:
        options.axis_selection_policy(
            policy::MaximumSpreadBuild<IndicesIterator, SamplesIterator>().feature_mask(feature_mask));
        break;
    case AxisPolicy::cycle_through_axes:
        options.axis_selection_policy(
            policy::CycleThroughAxesBuild<IndicesIterator, SamplesIterator>().feature_mask(feature_mask));
        break;
    }
    if (split == SplitPolicy::midpoint) {
        options.splitting_rule_policy(policy::MidpointRange<IndicesIterator, SamplesIterator>{});
    } else {
        options.splitting_rule_policy(policy::QuickselectMedianRange<IndicesIterator, SamplesIterator>{});
    }
    return options;
}

// A tree over the first `indices.size()` samples of `data`. `data` and `indices` must outlive it.
template <typename T>
auto make_tree(std::vector<T>&                      data,
               std::vector<std::size_t>&            indices,
               std::size_t                          n_features,
               const typename TreeType<T>::Options& options) -> TreeType<T> {
    return TreeType<T>(indices.begin(), indices.end(), data.begin(), data.end(), n_features, options);
}

// For the child process of a death test that is expected to crash on a library bug: no core file, so the
// crash is reported in milliseconds instead of after the core dump is written.
inline void disable_core_dumps() {
#if defined(__linux__)
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
}

}  // namespace ffcl::oracle
