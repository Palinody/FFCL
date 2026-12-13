// HDBSCAN::predict with VERBOSE=true goes through predict_verbose, a separate implementation that times
// each stage. The CMake target defines VERBOSE from the -DVERBOSE option, so this translation unit
// overrides it before the first include to test that path whatever the build was configured with.
#undef VERBOSE
#define VERBOSE true

#include <gtest/gtest.h>

#include "ffcl/hdbscan/HDBSCAN.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <cstddef>
#include <vector>

namespace {

namespace Fixture = ffcl::fixtures;

// The verbose path needs the same empty-input guard as the default one: it used to build an MST over
// zero samples.
TEST(HDBSCANVerboseTest, EmptyInputGivesNoLabels) {
    auto data    = std::vector<float>{};
    auto indices = Fixture::make_indices(0);
    auto indexer = Fixture::make_kdtree(data, indices, 2);

    EXPECT_TRUE(ffcl::HDBSCAN<decltype(indexer)>().predict(std::move(indexer)).empty());
}

// The verbose path labels the samples the way the default one does.
TEST(HDBSCANVerboseTest, RecoversTwoWellSeparatedSquares) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(4));

    const auto labels = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(labels.size(), 8u);
    EXPECT_EQ(Fixture::count_clusters(labels, std::size_t{0}), 2u);
}

}  // namespace
