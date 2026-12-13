#pragma once

// Brute-force oracles and deterministic random datasets for the tests that check FFCL against an
// independent implementation.
//
// Nothing here calls the library: every oracle is the textbook O(n^2) (or worse) definition, written in
// double precision, so a failure points at the accelerated code path and not at a shared helper.
//
// The lattice datasets put every coordinate on a multiple of 1/64. Such values, their differences and the
// squares and sums of those are exact in float and in double for the sizes used here, so a squared
// distance is the same whether it is computed with or without fma, in float or in double, in any order.
// Radii are then chosen half-way between two lattice squared distances, so no sample ever lies on the
// boundary of a ball and the comparison with the oracle is exact.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace ffcl::oracles {

// splitmix64: a tiny, portable generator, so a dataset is the same with every standard library.
class SplitMix64 {
  public:
    explicit SplitMix64(std::uint64_t seed)
      : state_{seed} {}

    auto next() -> std::uint64_t {
        std::uint64_t value = (state_ += 0x9E3779B97F4A7C15ULL);
        value               = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value               = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31);
    }

    // uniform in [0, bound)
    auto below(std::uint64_t bound) -> std::uint64_t {
        return next() % bound;
    }

    // uniform in [0, 1)
    auto unit() -> double {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }

  private:
    std::uint64_t state_;
};

inline constexpr double kLatticeStep = 1.0 / 64.0;

// `n_samples` rows of `n_features` coordinates, each a multiple of 1/64 in [0, levels / 64).
template <typename T>
auto lattice_samples(std::size_t n_samples, std::size_t n_features, std::uint64_t seed, std::uint64_t levels = 64)
    -> std::vector<T> {
    auto generator = SplitMix64(seed);
    auto data      = std::vector<T>(n_samples * n_features);
    for (auto& value : data) {
        value = static_cast<T>(static_cast<double>(generator.below(levels)) * kLatticeStep);
    }
    return data;
}

// The same with every row distinct.
template <typename T>
auto distinct_lattice_samples(std::size_t   n_samples,
                              std::size_t   n_features,
                              std::uint64_t seed,
                              std::uint64_t levels = 64) -> std::vector<T> {
    auto generator = SplitMix64(seed);
    auto seen      = std::set<std::vector<std::uint64_t>>{};
    auto data      = std::vector<T>{};
    data.reserve(n_samples * n_features);
    while (seen.size() < n_samples) {
        auto key = std::vector<std::uint64_t>(n_features);
        for (auto& coordinate : key) {
            coordinate = generator.below(levels);
        }
        if (seen.insert(key).second) {
            for (const auto coordinate : key) {
                data.push_back(static_cast<T>(static_cast<double>(coordinate) * kLatticeStep));
            }
        }
    }
    return data;
}

// Gaussian-ish blobs (sum of uniforms) around `centres`, `n_per_blob` samples each, generic real values.
template <typename T>
auto blobs(const std::vector<std::vector<double>>& centres, std::size_t n_per_blob, double spread, std::uint64_t seed)
    -> std::vector<T> {
    auto generator = SplitMix64(seed);
    auto data      = std::vector<T>{};
    for (const auto& centre : centres) {
        for (std::size_t sample_index = 0; sample_index < n_per_blob; ++sample_index) {
            for (const auto coordinate : centre) {
                const auto noise = (generator.unit() + generator.unit() + generator.unit() - 1.5) * spread;
                data.push_back(static_cast<T>(coordinate + noise));
            }
        }
    }
    return data;
}

// Uniform real values in [0, 1).
template <typename T>
auto uniform_reals(std::size_t n_samples, std::size_t n_features, std::uint64_t seed) -> std::vector<T> {
    auto generator = SplitMix64(seed);
    auto data      = std::vector<T>(n_samples * n_features);
    for (auto& value : data) {
        value = static_cast<T>(generator.unit());
    }
    return data;
}

// A squared lattice distance d^2 is a multiple of (1/64)^2. This radius squares to (m + 1/2) / 4096, half-way
// between two of them, so no lattice pair is exactly at the radius.
inline auto off_lattice_radius(std::size_t m) -> double {
    return std::sqrt((static_cast<double>(m) + 0.5) * kLatticeStep * kLatticeStep);
}

template <typename T>
auto squared_distance(const std::vector<T>& data, std::size_t n_features, std::size_t left, std::size_t right)
    -> double {
    auto sum = 0.0;
    for (std::size_t feature = 0; feature < n_features; ++feature) {
        const auto difference = static_cast<double>(data[left * n_features + feature]) -
                                static_cast<double>(data[right * n_features + feature]);
        sum += difference * difference;
    }
    return sum;
}

template <typename T>
auto distance(const std::vector<T>& data, std::size_t n_features, std::size_t left, std::size_t right) -> double {
    return std::sqrt(squared_distance(data, n_features, left, right));
}

// The squared distance from an arbitrary point to sample `index`.
template <typename T>
auto squared_distance_to(const std::vector<T>& data, std::size_t n_features, const T* point, std::size_t index)
    -> double {
    auto sum = 0.0;
    for (std::size_t feature = 0; feature < n_features; ++feature) {
        const auto difference =
            static_cast<double>(point[feature]) - static_cast<double>(data[index * n_features + feature]);
        sum += difference * difference;
    }
    return sum;
}

// The `k` smallest squared distances from sample `query` to every sample (itself included), sorted.
template <typename T>
auto knn_squared_distances(const std::vector<T>& data, std::size_t n_features, std::size_t query, std::size_t k)
    -> std::vector<double> {
    const auto n_samples = data.size() / n_features;
    auto       distances = std::vector<double>(n_samples);
    for (std::size_t index = 0; index < n_samples; ++index) {
        distances[index] = squared_distance(data, n_features, query, index);
    }
    std::ranges::sort(distances);
    distances.resize(std::min(k, n_samples));
    return distances;
}

// Every sample strictly within `radius` of sample `query`, sorted by index.
template <typename T>
auto radius_neighbours(const std::vector<T>& data, std::size_t n_features, std::size_t query, double radius)
    -> std::vector<std::size_t> {
    const auto n_samples  = data.size() / n_features;
    auto       neighbours = std::vector<std::size_t>{};
    for (std::size_t index = 0; index < n_samples; ++index) {
        if (squared_distance(data, n_features, query, index) < radius * radius) {
            neighbours.push_back(index);
        }
    }
    return neighbours;
}

// DBSCAN as FFCL defines it: a sample is core when more than `min_samples` samples (itself included) are
// strictly within `radius`; clusters are numbered 1, 2, ... in the order of their smallest core sample, and a
// border sample joins the cluster with the smallest label among its core neighbours. 0 is noise.
//
// Written as components of the core graph rather than as a frontier expansion, so it shares no structure with
// either of the library's paths.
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

    std::size_t next_label = 0;
    for (std::size_t seed = 0; seed < n_samples; ++seed) {
        if (!is_core[seed] || labels[seed] != 0) {
            continue;
        }
        labels[seed] = ++next_label;
        auto stack   = std::vector<std::size_t>{seed};
        while (!stack.empty()) {
            const auto current = stack.back();
            stack.pop_back();
            for (const auto neighbour : neighbours[current]) {
                if (is_core[neighbour] && labels[neighbour] == 0) {
                    labels[neighbour] = next_label;
                    stack.push_back(neighbour);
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

// The core distance of every sample: the distance to its k-th nearest sample, itself counted first, so k = 1
// is 0. A k beyond the sample count takes the furthest sample.
template <typename T>
auto core_distances(const std::vector<T>& data, std::size_t n_features, std::size_t k) -> std::vector<double> {
    const auto n_samples = data.size() / n_features;
    auto       cores     = std::vector<double>(n_samples, 0.0);
    if (k <= 1) {
        return cores;
    }
    for (std::size_t index = 0; index < n_samples; ++index) {
        const auto distances = knn_squared_distances(data, n_features, index, k);
        cores[index]         = std::sqrt(distances.back());
    }
    return cores;
}

template <typename T>
auto mutual_reachability(const std::vector<T>&      data,
                         std::size_t                n_features,
                         const std::vector<double>& cores,
                         std::size_t                left,
                         std::size_t                right) -> double {
    return std::max({cores[left], cores[right], distance(data, n_features, left, right)});
}

// The total weight of a minimum spanning tree of the complete mutual reachability graph (Prim, O(n^2)).
template <typename T>
auto prim_total_weight(const std::vector<T>& data, std::size_t n_features, std::size_t k) -> double {
    const auto n_samples = data.size() / n_features;
    if (n_samples < 2) {
        return 0.0;
    }
    const auto cores   = core_distances(data, n_features, k);
    auto       in_tree = std::vector<bool>(n_samples, false);
    auto       best    = std::vector<double>(n_samples, std::numeric_limits<double>::infinity());
    auto       total   = 0.0;
    best[0]            = 0.0;
    for (std::size_t iteration = 0; iteration < n_samples; ++iteration) {
        std::size_t next = n_samples;
        for (std::size_t index = 0; index < n_samples; ++index) {
            if (!in_tree[index] && (next == n_samples || best[index] < best[next])) {
                next = index;
            }
        }
        in_tree[next] = true;
        total += best[next];
        for (std::size_t index = 0; index < n_samples; ++index) {
            if (!in_tree[index]) {
                best[index] = std::min(best[index], mutual_reachability(data, n_features, cores, next, index));
            }
        }
    }
    return total;
}

// One Lloyd iteration at a time, in double, from `centroids`, until the assignment stops changing (or
// `max_iter` iterations). Ties go to the lowest centroid index; an empty cluster keeps its centroid.
template <typename T>
auto lloyd(const std::vector<T>& data, std::size_t n_features, std::vector<double> centroids, std::size_t max_iter)
    -> std::pair<std::vector<double>, std::vector<std::size_t>> {
    const auto n_samples   = data.size() / n_features;
    const auto n_centroids = centroids.size() / n_features;

    const auto assign = [&](const std::vector<double>& current) {
        auto assignment = std::vector<std::size_t>(n_samples);
        for (std::size_t index = 0; index < n_samples; ++index) {
            auto best_distance = std::numeric_limits<double>::infinity();
            for (std::size_t centroid = 0; centroid < n_centroids; ++centroid) {
                auto sum = 0.0;
                for (std::size_t feature = 0; feature < n_features; ++feature) {
                    const auto difference = static_cast<double>(data[index * n_features + feature]) -
                                            current[centroid * n_features + feature];
                    sum += difference * difference;
                }
                if (sum < best_distance) {
                    best_distance     = sum;
                    assignment[index] = centroid;
                }
            }
        }
        return assignment;
    };
    auto assignment = assign(centroids);
    for (std::size_t iteration = 0; iteration < max_iter; ++iteration) {
        auto sums  = std::vector<double>(centroids.size(), 0.0);
        auto sizes = std::vector<std::size_t>(n_centroids, 0);
        for (std::size_t index = 0; index < n_samples; ++index) {
            ++sizes[assignment[index]];
            for (std::size_t feature = 0; feature < n_features; ++feature) {
                sums[assignment[index] * n_features + feature] +=
                    static_cast<double>(data[index * n_features + feature]);
            }
        }
        for (std::size_t centroid = 0; centroid < n_centroids; ++centroid) {
            if (sizes[centroid] == 0) {
                continue;
            }
            for (std::size_t feature = 0; feature < n_features; ++feature) {
                centroids[centroid * n_features + feature] =
                    sums[centroid * n_features + feature] / static_cast<double>(sizes[centroid]);
            }
        }
        auto next_assignment = assign(centroids);
        if (next_assignment == assignment) {
            break;
        }
        assignment = std::move(next_assignment);
    }
    return {centroids, assignment};
}

// The sum over the samples of the distance to the nearest medoid.
template <typename T>
auto medoids_total_deviation(const std::vector<T>&           data,
                             std::size_t                     n_features,
                             const std::vector<std::size_t>& medoids) -> double {
    const auto n_samples = data.size() / n_features;
    auto       total     = 0.0;
    for (std::size_t index = 0; index < n_samples; ++index) {
        auto nearest = std::numeric_limits<double>::infinity();
        for (const auto medoid : medoids) {
            nearest = std::min(nearest, distance(data, n_features, index, medoid));
        }
        total += nearest;
    }
    return total;
}

// The mean medoid silhouette, 1 - d1 / d2 per sample (d1 and d2 the distances to the nearest and the second
// nearest medoid; 0 when d2 is 0).
template <typename T>
auto medoid_silhouette(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& medoids)
    -> double {
    const auto n_samples = data.size() / n_features;
    auto       total     = 0.0;
    for (std::size_t index = 0; index < n_samples; ++index) {
        auto first  = std::numeric_limits<double>::infinity();
        auto second = std::numeric_limits<double>::infinity();
        for (const auto medoid : medoids) {
            const auto value = distance(data, n_features, index, medoid);
            if (value < first) {
                second = first;
                first  = value;
            } else if (value < second) {
                second = value;
            }
        }
        total += second > 0.0 ? 1.0 - first / second : 0.0;
    }
    return total / static_cast<double>(n_samples);
}

// Every way of swapping one medoid for one non-medoid sample.
inline auto single_swaps(std::size_t n_samples, const std::vector<std::size_t>& medoids)
    -> std::vector<std::vector<std::size_t>> {
    auto swaps = std::vector<std::vector<std::size_t>>{};
    for (std::size_t position = 0; position < medoids.size(); ++position) {
        for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
            if (std::ranges::find(medoids, candidate) != medoids.end()) {
                continue;
            }
            auto swapped      = medoids;
            swapped[position] = candidate;
            swaps.push_back(std::move(swapped));
        }
    }
    return swaps;
}

// PAM's greedy BUILD: the first medoid minimises the total deviation, every next one reduces it the most.
// Ties go to the lowest sample index.
template <typename T>
auto pam_build(const std::vector<T>& data, std::size_t n_features, std::size_t n_medoids) -> std::vector<std::size_t> {
    const auto n_samples = data.size() / n_features;
    auto       medoids   = std::vector<std::size_t>{};
    for (std::size_t round = 0; round < n_medoids; ++round) {
        auto        best_total = std::numeric_limits<double>::infinity();
        std::size_t best_index = 0;
        for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
            if (std::ranges::find(medoids, candidate) != medoids.end()) {
                continue;
            }
            auto trial = medoids;
            trial.push_back(candidate);
            const auto total = medoids_total_deviation(data, n_features, trial);
            if (total < best_total) {
                best_total = total;
                best_index = candidate;
            }
        }
        medoids.push_back(best_index);
    }
    return medoids;
}

// The silhouette of every sample (Rousseeuw 1987): s = (b - a) / max(a, b), and 0 for a sample alone in its
// cluster.
template <typename T, typename Label>
auto silhouette(const std::vector<T>& data, std::size_t n_features, const std::vector<Label>& labels)
    -> std::vector<double> {
    const auto n_samples = data.size() / n_features;
    auto       scores    = std::vector<double>(n_samples, 0.0);
    for (std::size_t index = 0; index < n_samples; ++index) {
        auto own_sum   = 0.0;
        auto own_count = std::size_t{0};
        auto other     = std::vector<std::pair<double, std::size_t>>{};
        auto others    = std::vector<Label>{};
        for (std::size_t other_index = 0; other_index < n_samples; ++other_index) {
            if (other_index == index) {
                continue;
            }
            const auto value = distance(data, n_features, index, other_index);
            if (labels[other_index] == labels[index]) {
                own_sum += value;
                ++own_count;
            } else {
                const auto found = std::ranges::find(others, labels[other_index]);
                if (found == others.end()) {
                    others.push_back(labels[other_index]);
                    other.emplace_back(value, 1);
                } else {
                    auto& [sum, count] = other[static_cast<std::size_t>(found - others.begin())];
                    sum += value;
                    ++count;
                }
            }
        }
        if (own_count == 0 || other.empty()) {
            continue;
        }
        const auto a = own_sum / static_cast<double>(own_count);
        auto       b = std::numeric_limits<double>::infinity();
        for (const auto& [sum, count] : other) {
            b = std::min(b, sum / static_cast<double>(count));
        }
        scores[index] = (b - a) / std::max(a, b);
    }
    return scores;
}

}  // namespace ffcl::oracles
