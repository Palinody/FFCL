// The indexer capabilities: the concepts an algorithm is written against, and the two searches a KD-tree has
// to answer for them. Both are compared with a brute force over the same samples, which is the definition of
// "within the radius" and "the k nearest" without any pruning.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/search/Indexer.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace {

using Samples  = ffcl::SamplesView<const float>;
using TreeType = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;
using GridType = ffcl::datastruct::grid::SparseGrid<Samples>;

// A tree indexes floating point and signed integral features, but a grid and the clustering algorithms need
// floating point, so only the floating point tree models the capabilities.
static_assert(ffcl::indexer<TreeType>);
static_assert(ffcl::radius_index<TreeType>);
static_assert(ffcl::knn_index<TreeType>);

static_assert(ffcl::indexer<GridType>);
static_assert(ffcl::radius_index<GridType>);
// a grid buckets the samples, it does not rank them by distance
static_assert(!ffcl::knn_index<GridType>);

// A type with the sample range but no search models neither search capability.
struct SampleRangeOnly {
    using IndexType       = std::size_t;
    using DataType        = float;
    using SamplesViewType = Samples;

    auto n_samples() const -> std::size_t {
        return 0;
    }
    auto n_features() const -> std::size_t {
        return 0;
    }
    auto samples() const -> const SamplesViewType&;
    auto features(std::size_t) const -> ffcl::row_span_t<Samples>;
};

static_assert(ffcl::indexer<SampleRangeOnly>);
static_assert(!ffcl::radius_index<SampleRangeOnly>);
static_assert(!ffcl::knn_index<SampleRangeOnly>);

// The tree reorders the caller's index array in place and reads the samples through the view, so both have to
// outlive it.
auto make_indices(std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
}

auto squared_distance(const std::vector<float>& data,
                      std::size_t               n_features,
                      std::size_t               left_index,
                      std::size_t               right_index) -> double {
    // accumulated in the feature type and widened, exactly as the library's kernel does, so the two agree to
    // the last bit
    auto squared = 0.0F;

    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        const auto difference =
            data[left_index * n_features + feature_index] - data[right_index * n_features + feature_index];
        squared += difference * difference;
    }
    return static_cast<double>(squared);
}

// The radius search visits exactly the samples the definition names, the query sample included, and reports
// whether the visitor stopped it.
TEST(IndexerTest, RadiusSearchMatchesTheBruteForce) {
    constexpr std::size_t kSamples   = 300;
    constexpr std::size_t kNFeatures = 3;

    const auto data    = ffcl::fixtures::uniform_samples(kSamples, kNFeatures, 0.0F, 20.0F);
    auto       indices = make_indices(kSamples);
    const auto samples = Samples(data.data(), kSamples, kNFeatures);
    const auto tree    = TreeType(std::span<std::size_t>(indices), samples);

    for (const double radius : {0.5, 1.5, 4.0}) {
        const auto squared_radius = radius * radius;

        for (std::size_t query_index = 0; query_index < kSamples; query_index += 37) {
            auto expected = std::vector<std::size_t>{};
            for (std::size_t sample_index = 0; sample_index < kSamples; ++sample_index) {
                if (squared_distance(data, kNFeatures, query_index, sample_index) < squared_radius) {
                    expected.push_back(sample_index);
                }
            }
            auto actual = std::vector<std::size_t>{};
            tree.radius_search(query_index, squared_radius, [&actual](std::size_t neighbour_index) {
                actual.push_back(neighbour_index);
                return false;
            });

            std::sort(actual.begin(), actual.end());
            EXPECT_EQ(actual, expected) << "query " << query_index << " radius " << radius;
        }
    }
}

// A visitor that returns true stops the walk, and the walk reports that it did.
TEST(IndexerTest, RadiusSearchStopsWhenTheVisitorAsks) {
    constexpr std::size_t kNFeatures = 2;

    // a line of 100 samples one apart
    auto data = std::vector<float>{};
    for (std::size_t sample_index = 0; sample_index < 100; ++sample_index) {
        data.push_back(static_cast<float>(sample_index));
        data.push_back(0.0F);
    }

    auto       indices = make_indices(100);
    const auto samples = Samples(data.data(), 100, kNFeatures);
    const auto tree    = TreeType(std::span<std::size_t>(indices), samples);

    auto       n_visited = std::size_t{0};
    const bool stopped   = tree.radius_search(50, 10.0 * 10.0, [&n_visited](std::size_t) {
        ++n_visited;
        return n_visited == 3;
    });

    EXPECT_TRUE(stopped);
    EXPECT_EQ(n_visited, 3u);
}

// The k-nearest search returns the k smallest squared distances, closest first, the query sample included.
TEST(IndexerTest, KNearestNeighborsMatchesTheBruteForce) {
    constexpr std::size_t kSamples   = 200;
    constexpr std::size_t kNFeatures = 2;

    const auto data    = ffcl::fixtures::uniform_samples(kSamples, kNFeatures, 0.0F, 20.0F);
    auto       indices = make_indices(kSamples);
    const auto samples = Samples(data.data(), kSamples, kNFeatures);
    const auto tree    = TreeType(std::span<std::size_t>(indices), samples);

    for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{40}}) {
        for (std::size_t query_index = 0; query_index < kSamples; query_index += 23) {
            auto expected = std::vector<std::pair<double, std::size_t>>{};
            for (std::size_t sample_index = 0; sample_index < kSamples; ++sample_index) {
                expected.emplace_back(squared_distance(data, kNFeatures, query_index, sample_index), sample_index);
            }
            std::sort(expected.begin(), expected.end());
            expected.resize(k);

            auto actual = std::vector<std::pair<double, std::size_t>>{};
            tree.k_nearest_neighbors(query_index, k, [&actual](std::size_t neighbour_index, double squared_distance) {
                actual.emplace_back(squared_distance, neighbour_index);
            });

            ASSERT_EQ(actual.size(), k) << "query " << query_index << " k " << k;

            // the query sample is its own nearest neighbour
            EXPECT_EQ(actual.front().second, query_index);

            // the kernel's accumulation order is not the brute force's, so the distances agree to the float
            // rounding of the feature type, not bit for bit
            for (std::size_t rank = 0; rank < k; ++rank) {
                EXPECT_NEAR(actual[rank].first, expected[rank].first, 1e-5)
                    << "query " << query_index << " k " << k << " rank " << rank;
            }
        }
    }
}

// Zero neighbours is a valid answer, not a crash.
TEST(IndexerTest, KNearestNeighborsOfNothingIsEmpty) {
    const auto data    = std::vector<float>{0.0F, 0.0F, 1.0F, 0.0F};
    auto       indices = make_indices(2);
    const auto samples = Samples(data.data(), 2, 2);
    const auto tree    = TreeType(std::span<std::size_t>(indices), samples);

    auto n_visited = std::size_t{0};
    tree.k_nearest_neighbors(0, 0, [&n_visited](std::size_t, double) { ++n_visited; });

    EXPECT_EQ(n_visited, 0u);
}

}  // namespace
