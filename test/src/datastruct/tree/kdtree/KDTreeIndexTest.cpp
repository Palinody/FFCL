#include <gtest/gtest.h>

#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

using TreeType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator, std::vector<float>::iterator>;

auto make_tree(std::vector<float>& data, std::vector<std::size_t>& indices, std::size_t n_features) -> TreeType {
    return TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);
}

auto squared_distance(const std::vector<float>& data,
                      std::size_t               n_features,
                      std::size_t               left_sample_index,
                      std::size_t               right_sample_index) -> double {
    return static_cast<double>(
        ffcl::fixtures::reference_squared_euclidean_distance(data.data() + left_sample_index * n_features,
                                                             data.data() + right_sample_index * n_features,
                                                             n_features));
}

// The radius query returns exactly the samples strictly within the radius, the query itself included.
TEST(KDTreeIndexTest, RangeSearchMatchesTheBruteForceNeighbourhood) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        auto       data      = ffcl::fixtures::uniform_samples(/*n_samples=*/400, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;
        const auto radius    = 0.9F;

        auto indices = std::vector<std::size_t>(n_samples);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        const auto tree = make_tree(data, indices, n_features);

        const auto squared_radius = static_cast<double>(radius) * static_cast<double>(radius);

        for (std::size_t query_index = 0; query_index < n_samples; ++query_index) {
            auto actual = std::vector<std::size_t>{};
            tree.range_search(tree.features_range_first(query_index),
                              tree.features_range_last(query_index),
                              radius,
                              [&actual](const std::size_t& neighbour_index) {
                                  actual.push_back(neighbour_index);
                                  return false;
                              });
            std::sort(actual.begin(), actual.end());

            auto expected = std::vector<std::size_t>{};
            for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
                if (squared_distance(data, n_features, query_index, sample_index) < squared_radius) {
                    expected.push_back(sample_index);
                }
            }
            EXPECT_EQ(actual, expected) << "n_features " << n_features << " query " << query_index;
        }
    }
}

// A query is one sample of the tree: the searches read `n_features()` coordinates from it, so a shorter one is
// read past its end and a longer one is silently truncated. Both are rejected.
TEST(KDTreeIndexTest, AQueryWithAnotherFeatureCountIsRejected) {
    auto data    = std::vector<float>{0, 0, 1, 0, 0, 1, 5, 5};
    auto indices = std::vector<std::size_t>{0, 1, 2, 3};

    const auto tree = make_tree(data, indices, /*n_features=*/2);

    auto       one_feature    = std::vector<float>{0};
    auto       three_features = std::vector<float>{0, 0, 0};
    const auto keep_going     = [](const std::size_t&) { return false; };
    const auto keep_going_knn = [](const std::size_t&, double) { return false; };

    EXPECT_THROW(tree.range_search(one_feature.begin(), one_feature.end(), 2.0F, keep_going), std::invalid_argument);
    EXPECT_THROW(tree.range_search(three_features.begin(), three_features.end(), 2.0F, keep_going),
                 std::invalid_argument);
    EXPECT_THROW(tree.k_nearest_neighbors(one_feature.begin(), one_feature.end(), 2, keep_going_knn),
                 std::invalid_argument);
    EXPECT_THROW(tree.k_nearest_neighbors(three_features.begin(), three_features.end(), 2, keep_going_knn),
                 std::invalid_argument);
}

TEST(KDTreeIndexTest, RangeSearchStopsWhenTheVisitorAsks) {
    const auto n_features = std::size_t{2};
    auto       data       = std::vector<float>{};
    for (std::size_t sample_index = 0; sample_index < 40; ++sample_index) {
        data.insert(data.end(), {static_cast<float>(sample_index) * 0.1F, 0.0F});
    }
    auto indices = std::vector<std::size_t>(40);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    const auto tree   = make_tree(data, indices, n_features);
    const auto radius = 1.0F;

    std::size_t n_visited = 0;
    const bool  stopped   = tree.range_search(tree.features_range_first(20),
                                              tree.features_range_last(20),
                                              radius,
                                              [&n_visited](const std::size_t&) {
                                               ++n_visited;
                                               return n_visited == 3;
                                              });

    EXPECT_TRUE(stopped);
    EXPECT_EQ(n_visited, 3u);
}

// The k-nearest query is the capability HDBSCAN is written against. It returns the k closest samples,
// closest first, ties by index.
TEST(KDTreeIndexTest, KNearestNeighborsMatchesTheBruteForceOrder) {
    for (const auto n_features : {std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        auto       data      = ffcl::fixtures::uniform_samples(/*n_samples=*/300, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;

        auto indices = std::vector<std::size_t>(n_samples);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        const auto tree = make_tree(data, indices, n_features);

        for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{50}}) {
            for (const std::size_t query_index : {std::size_t{0}, std::size_t{13}, std::size_t{299}}) {
                auto actual = std::vector<std::pair<double, std::size_t>>{};
                tree.k_nearest_neighbors(tree.features_range_first(query_index),
                                         tree.features_range_last(query_index),
                                         k,
                                         [&actual](const std::size_t& sample_index, double squared) {
                                             actual.emplace_back(squared, sample_index);
                                             return false;
                                         });

                auto expected = std::vector<std::pair<double, std::size_t>>{};
                for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
                    expected.emplace_back(squared_distance(data, n_features, query_index, sample_index), sample_index);
                }
                std::sort(expected.begin(), expected.end());
                expected.resize(std::min(k, n_samples));

                ASSERT_EQ(actual.size(), expected.size())
                    << "n_features " << n_features << " k " << k << " query " << query_index;
                for (std::size_t rank = 0; rank < actual.size(); ++rank) {
                    // the unrolled kernel accumulates in a different order from the reference, so the
                    // squared distances agree to within a float rounding step
                    EXPECT_EQ(actual[rank].second, expected[rank].second)
                        << "n_features " << n_features << " k " << k << " query " << query_index << " rank " << rank;
                    EXPECT_NEAR(actual[rank].first, expected[rank].first, expected[rank].first * 1e-5 + 1e-4)
                        << "n_features " << n_features << " k " << k << " query " << query_index << " rank " << rank;
                }
            }
        }
    }
}

// A tree models both capabilities; a k-nearest index is not necessarily a tree, so the two traits are
// independent.
TEST(KDTreeIndexTest, ModelsTheTreeKnnAndRadiusCapabilities) {
    static_assert(ffcl::common::is_tree_index_v<TreeType>, "a tree is a tree index");
    static_assert(ffcl::common::is_knn_index_v<TreeType>, "a tree answers k-nearest queries");
    static_assert(ffcl::common::is_radius_index_v<TreeType>, "a tree answers radius queries");
}

}  // namespace
