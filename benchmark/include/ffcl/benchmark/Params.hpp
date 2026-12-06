#pragma once

// The parameters shared with benchmark_references/scripts/benchmark_reference.py. Keep the two in
// sync: the tables are only meaningful when both sides use the same settings.

#include <cstddef>

namespace ffcl::benchmark {

inline constexpr std::size_t k_n_queries         = 1000;
inline constexpr std::size_t k_knn               = 2;
inline constexpr std::size_t k_min_cluster_size  = 20;
inline constexpr std::size_t k_n_centroids       = 8;
inline constexpr std::size_t k_n_medoids         = 8;
inline constexpr float       k_dbscan_radius     = 0.5f;
// FFCL's core test is strictly `size() > min_samples` and its radius buffer includes the query
// sample, so min_samples = 4 is what matches the references' min_pts = 5.
inline constexpr std::size_t k_dbscan_min_samples = 4;

}  // namespace ffcl::benchmark
