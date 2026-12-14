// libFuzzer target over the clustering entry points.
//
// Build (clang only, kept out of the default build):
//
//   cmake -B fuzz/build -DFFCL_FUZZ=ON -DCMAKE_CXX_COMPILER=clang++ .
//   cmake --build fuzz/build -j
//   ./fuzz/build/ffcl_fuzz_clustering -max_total_time=120 -artifact_prefix=fuzz/corpus/crash-
//
// The input is a small structured record rather than raw bytes:
//
//   [0]      sample count         0 .. 32
//   [1]      feature count        1 .. 4   (1-3 take the DBSCAN grid path, 4 the tree path)
//   [2..]    coordinates          one byte each, decoded to a value or to NaN / +Inf / -Inf
//   [...]    eps, min_samples, k
//
// The invariants are the ones that must hold for *any* input the library accepts: a label per sample,
// every label in range, at most n clusters, and the DBSCAN connectivity guarantee that two core points
// within eps of each other carry the same label. Anything else (a crash, a hang, an out-of-range label)
// is a bug.

#include <ffcl/common/math/Finite.hpp>
#include <ffcl/dbscan.hpp>
#include <ffcl/hdbscan.hpp>
#include <ffcl/kmeans.hpp>
#include <ffcl/kmedoids.hpp>
#include <ffcl/search.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

using dType = float;

constexpr std::size_t kMaxSamples  = 32;
constexpr std::size_t kMaxFeatures = 4;

// A forward-only reader over the fuzz bytes. Running out of input yields zeros, so every prefix of a
// corpus entry is a valid input.
class Reader {
  public:
    Reader(const std::uint8_t* data, std::size_t size)
      : data_{data}
      , size_{size} {}

    auto byte() -> std::uint8_t {
        if (position_ >= size_) {
            return 0;
        }
        return data_[position_++];
    }

    // A coordinate: three byte values are reserved for the non-finite cases the library has to reject,
    // everything else maps onto [-8, 8].
    auto coordinate() -> dType {
        const auto raw = byte();

        switch (raw) {
        case 0xFF:
            return std::numeric_limits<dType>::quiet_NaN();
        case 0xFE:
            return std::numeric_limits<dType>::infinity();
        case 0xFD:
            return -std::numeric_limits<dType>::infinity();
        default:
            break;
        }
        return static_cast<dType>(static_cast<int>(raw) - 128) / 16.0f;
    }

  private:
    const std::uint8_t* data_;
    std::size_t         size_;
    std::size_t         position_ = 0;
};

auto squared_distance(const dType* left, const dType* right, std::size_t n_features) -> double {
    auto sum = 0.0;

    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        const auto difference = static_cast<double>(left[feature_index]) - static_cast<double>(right[feature_index]);
        sum += difference * difference;
    }
    return sum;
}

// Number of samples strictly within `radius` of `sample_index`, the sample itself included. This is the
// convention FFCL's radius buffer uses, and DBSCAN's core test is `count > min_samples`.
auto neighbourhood_size(const std::vector<dType>& samples,
                        std::size_t               n_samples,
                        std::size_t               n_features,
                        std::size_t               sample_index,
                        dType                     radius) -> std::size_t {
    const auto squared_radius = static_cast<double>(radius) * static_cast<double>(radius);
    auto       count          = std::size_t{0};

    for (std::size_t other_index = 0; other_index < n_samples; ++other_index) {
        if (squared_distance(&samples[sample_index * n_features], &samples[other_index * n_features], n_features) <
            squared_radius) {
            ++count;
        }
    }
    return count;
}

template <typename Labels>
void check_labels(const Labels& labels, std::size_t n_samples) {
    if (labels.size() != n_samples) {
        __builtin_trap();
    }
    for (const auto& label : labels) {
        if (static_cast<std::size_t>(label) > n_samples) {
            __builtin_trap();
        }
    }
    const auto distinct = std::set<std::size_t>(labels.begin(), labels.end()).size();
    if (distinct > n_samples) {
        __builtin_trap();
    }
}

// DBSCAN: a core sample is never noise, and two core samples within eps share a label.
void check_dbscan(const std::vector<dType>&       samples,
                  std::size_t                     n_samples,
                  std::size_t                     n_features,
                  dType                           radius,
                  std::size_t                     min_samples,
                  const std::vector<std::size_t>& labels) {
    if (labels.size() != n_samples) {
        __builtin_trap();
    }
    auto core = std::vector<char>(n_samples, 0);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        core[sample_index] =
            neighbourhood_size(samples, n_samples, n_features, sample_index, radius) > min_samples ? char{1} : char{0};
        if (core[sample_index] && labels[sample_index] == 0) {
            // a core sample is always part of a cluster
            __builtin_trap();
        }
    }
    for (std::size_t left = 0; left < n_samples; ++left) {
        if (!core[left]) {
            continue;
        }
        for (std::size_t right = left + 1; right < n_samples; ++right) {
            if (!core[right]) {
                continue;
            }
            const auto squared =
                squared_distance(&samples[left * n_features], &samples[right * n_features], n_features);

            if (squared < static_cast<double>(radius) * static_cast<double>(radius) && labels[left] != labels[right]) {
                // two core samples within eps must be in the same cluster
                __builtin_trap();
            }
        }
    }
}

}  // namespace

extern "C" auto LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) -> int {
    if (size < 2) {
        return 0;
    }
    auto reader = Reader{data, size};

    const std::size_t n_samples  = static_cast<std::size_t>(reader.byte()) % (kMaxSamples + 1);
    const std::size_t n_features = 1 + static_cast<std::size_t>(reader.byte()) % kMaxFeatures;

    auto samples        = std::vector<dType>(n_samples * n_features);
    auto has_non_finite = false;
    for (auto& value : samples) {
        value          = reader.coordinate();
        has_non_finite = has_non_finite || !ffcl::common::is_finite_value(value);
    }

    // eps in [0.05, 4], min_samples in [0, 7], k in [1, 8]
    const auto radius      = static_cast<dType>(0.05 + static_cast<double>(reader.byte()) / 255.0 * 3.95);
    const auto min_samples = static_cast<std::size_t>(reader.byte() % 8);
    const auto k           = 1 + static_cast<std::size_t>(reader.byte() % 8);

    using IndicesIterator = std::vector<std::size_t>::iterator;
    using SamplesIterator = std::vector<dType>::iterator;
    using IndexerType     = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>;

    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    auto make_tree = [&]() {
        return IndexerType(indices.begin(), indices.end(), samples.begin(), samples.end(), n_features);
    };

    try {
        // --- index build ------------------------------------------------------------------------
        auto tree = make_tree();
        if (tree.n_samples() != n_samples) {
            __builtin_trap();
        }

        // --- kNN and radius ---------------------------------------------------------------------
        if (n_samples != 0) {
            auto searcher = ffcl::search::SingleTreeTraverser<IndexerType>(make_tree());

            const auto query_index = static_cast<std::size_t>(reader.byte()) % n_samples;

            auto knn_buffer =
                searcher(ffcl::search::buffer::Unsorted<SamplesIterator>(searcher.features_range_first(query_index),
                                                                         searcher.features_range_last(query_index),
                                                                         k));
            if (knn_buffer.size() > k || knn_buffer.size() > n_samples) {
                __builtin_trap();
            }
            // the buffer is called `Unsorted`: it keeps the k best candidates, not in distance order
            auto ball_view = ffcl::datastruct::bounds::BallView(searcher.features_range_first(query_index),
                                                                searcher.features_range_last(query_index),
                                                                radius);
            using BallType = decltype(ball_view);
            auto radius_buffer =
                searcher(ffcl::search::buffer::Unsorted<SamplesIterator, BallType>(std::move(ball_view)));
            if (radius_buffer.size() > n_samples) {
                __builtin_trap();
            }
            for (const auto& distance : radius_buffer.distances()) {
                if (!(distance < radius)) {
                    __builtin_trap();
                }
            }
        }

        // --- DBSCAN -----------------------------------------------------------------------------
        {
            auto dbscan = ffcl::DBSCAN<IndexerType>();
            dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));
            const auto labels = dbscan.predict(samples.begin(), samples.end(), n_features);
            check_dbscan(samples, n_samples, n_features, radius, min_samples, labels);
        }

        // --- HDBSCAN ----------------------------------------------------------------------------
        {
            auto hdbscan = ffcl::HDBSCAN<IndexerType>();
            hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options()
                                    .k_nearest_neighbors(k)
                                    .min_cluster_size(1 + static_cast<std::size_t>(reader.byte()) % 8)
                                    .allow_single_cluster(true));
            const auto labels = hdbscan.predict(make_tree());
            check_labels(labels, n_samples);
        }

        // --- KMeans -----------------------------------------------------------------------------
        {
            const auto n_clusters = 1 + static_cast<std::size_t>(reader.byte()) % 4;

            auto kmeans = ffcl::KMeans<dType>(n_clusters);
            kmeans.set_options(typename ffcl::KMeans<dType>::Options().n_init(1).max_iter(20));
            const auto centroids = kmeans.fit(samples.begin(), samples.end(), n_features);
            const auto labels    = kmeans.predict(samples.begin(), samples.end(), n_features);
            check_labels(labels, n_samples);
            // an empty input has no centroids to place; otherwise there is one per cluster
            if (n_samples != 0 && centroids.size() != n_clusters * n_features) {
                __builtin_trap();
            }
        }

        // --- KMedoids ---------------------------------------------------------------------------
        if (n_samples != 0) {
            const auto n_medoids = std::min<std::size_t>(n_samples, 1 + static_cast<std::size_t>(reader.byte()) % 4);

            auto       kmedoids = ffcl::KMedoids<dType>(n_medoids);
            const auto medoids  = kmedoids.fit(samples.begin(), samples.end(), n_features);
            if (medoids.size() != n_medoids) {
                __builtin_trap();
            }
            for (const auto medoid : medoids) {
                if (medoid >= n_samples) {
                    __builtin_trap();
                }
            }
            const auto labels = kmedoids.predict(samples.begin(), samples.end(), n_features);
            check_labels(labels, n_samples);
        }
    } catch (const std::invalid_argument&) {
        // The only documented exception is the non-finite input check. On finite input the options are
        // valid, so an invalid_argument there is a bug too.
        if (!has_non_finite) {
            __builtin_trap();
        }
    } catch (const std::exception&) {
        // Every other exception is a library bug: the fuzzer has to surface it, not swallow it.
        __builtin_trap();
    }
    return 0;
}
