// The VERBOSE=true HDBSCAN path prints per-stage timings. It is a separate translation unit because the switch
// is a compile-time macro: the rest of the tests build the quiet path.

#ifdef VERBOSE
#undef VERBOSE
#endif
#define VERBOSE 1

#include "ffcl/hdbscan/HDBSCAN.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <vector>

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

TEST(HDBSCANVerboseTest, EmptyInputReturnsAnEmptyResult) {
    auto data         = std::vector<dType>{};
    auto indices      = std::vector<std::size_t>{};
    auto samples      = ffcl::make_samples_view(data, 2);
    using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;

    auto indexer = IndexerType(std::span<std::size_t>(indices), samples);

    auto hdbscan = ffcl::HDBSCAN<IndexerType>();
    EXPECT_TRUE(hdbscan.predict(std::move(indexer)).empty());
}

TEST(HDBSCANVerboseTest, OneSampleStillReturnsOneLabel) {
    auto data    = std::vector<dType>{0.0f, 0.0f};
    auto indices = Fixture::make_indices(1);

    auto indexer      = Fixture::make_kdtree(data, indices, 2);
    using IndexerType = decltype(indexer);

    auto hdbscan = ffcl::HDBSCAN<IndexerType>();
    hdbscan.set_options(
        typename ffcl::HDBSCAN<IndexerType>::Options().k_nearest_neighbors(1).min_cluster_size(1).allow_single_cluster(
            true));

    const auto labels = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(labels.size(), 1u);
    EXPECT_EQ(labels[0], 1u);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
