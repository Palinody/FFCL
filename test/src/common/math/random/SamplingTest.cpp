#include <gtest/gtest.h>

#include "ffcl/common/math/random/Sampling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {

namespace sampling = ffcl::common::math::random;

TEST(SamplingTest, SelectNElementsReturnsRequestedCount) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    const auto selection = sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{4});

    EXPECT_EQ(selection.size(), 4u);
}

TEST(SamplingTest, SelectNElementsReturnsDistinctIndices) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    const auto selection = sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{5});

    const auto distinct = std::unordered_set<std::size_t>(selection.begin(), selection.end());

    EXPECT_EQ(distinct.size(), selection.size()) << "the selection contains duplicates";
}

TEST(SamplingTest, SelectNElementsOnlyReturnsValuesFromTheRange) {
    auto indices = std::vector<std::size_t>{10, 11, 12, 13, 14};

    const auto selection = sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{3});

    for (const auto& value : selection) {
        EXPECT_GE(value, 10u);
        EXPECT_LE(value, 14u);
    }
}

// The spatial uniform start draws each coordinate from the [min, max] of its feature. The maximum
// started from numeric_limits::min(), the smallest *positive* float, so for a feature whose values are
// all negative the draws went up to 0: on samples in [-10, -5] x [-10, -5], 64 centroids had about half
// their coordinates above -5.
TEST(SamplingTest, SpatialUniformStaysInsideTheBoundingBoxOfNegativeSamples) {
    const auto samples = std::vector<float>{-10, -10, -5, -5, -7, -8, -6, -9};

    const auto centroids = sampling::init_spatial_uniform(samples.begin(), samples.end(), 2, 64);

    ASSERT_EQ(centroids.size(), 128u);
    for (const auto& value : centroids) {
        EXPECT_GE(value, -10.0f);
        EXPECT_LE(value, -5.0f);
    }
}

// Drawing more distinct elements than there are was only an assert, compiled out of a release build:
// KMeans with init_uniform and 10 centroids for 4 samples read and wrote past the end of the 4
// candidates (ASan: heap-buffer-overflow in select_n_elements). It is an argument error.
TEST(SamplingTest, DrawingMoreDistinctElementsThanThereAreIsRejected) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3};
    EXPECT_THROW(sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{5}), std::invalid_argument);
    EXPECT_EQ(sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{4}).size(), 4u);

    EXPECT_THROW(sampling::make_n_elements_from_interval<std::size_t>(5, {0, 4}), std::invalid_argument);
    EXPECT_THROW(sampling::make_n_elements_from_interval<int>(1, {4, 0}), std::invalid_argument);
    EXPECT_EQ(sampling::make_n_elements_from_interval<std::size_t>(4, {0, 4}).size(), 4u);

    const auto samples = std::vector<float>{0, 0, 1, 1, 5, 5, 6, 6};
    EXPECT_THROW(sampling::init_uniform(samples.begin(), samples.end(), 2, 10), std::invalid_argument);
    EXPECT_EQ(sampling::init_uniform(samples.begin(), samples.end(), 2, 4).size(), 8u);
}

// select_n_random_samples_from_indices called select_n_elements without the count and did not compile
// once instantiated. It returns n_choices distinct samples among the given indices, clipped to their
// number.
TEST(SamplingTest, SelectNRandomSamplesFromIndicesDrawsAmongTheIndices) {
    const auto samples = std::vector<int>{0, 0, 1, 1, 5, 5, 7, 7};
    const auto indices = std::vector<std::size_t>{0, 2, 3};

    for (const std::size_t n_choices : {std::size_t{1}, std::size_t{3}, std::size_t{5}}) {
        const auto selection = sampling::select_n_random_samples_from_indices(indices.begin(),
                                                                              indices.end(),
                                                                              samples.begin(),
                                                                              samples.end(),
                                                                              2,
                                                                              n_choices);

        const auto n_selected = std::min<std::size_t>(n_choices, 3);
        ASSERT_EQ(selection.size(), 2 * n_selected) << "n_choices " << n_choices;

        auto first_coordinates = std::unordered_set<int>{};
        for (std::size_t row = 0; row < n_selected; ++row) {
            EXPECT_EQ(selection[2 * row], selection[2 * row + 1]);
            EXPECT_TRUE(selection[2 * row] == 0 || selection[2 * row] == 5 || selection[2 * row] == 7)
                << "sample (" << selection[2 * row] << ", " << selection[2 * row + 1] << ") is not one of the indices";
            first_coordinates.insert(selection[2 * row]);
        }
        EXPECT_EQ(first_coordinates.size(), n_selected) << "the selection repeats a sample";
    }
}

// Every draw takes an engine: two engines with the same seed draw the same selection, whatever was drawn from the
// calling thread's engine in between.
TEST(SamplingTest, EngineSeededDrawsAreReproducible) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto data    = std::vector<float>{0, 0, 1, 1, 5, 5, 7, 7, -2, 3};

    const auto draw_all = [&](std::uint64_t seed) {
        auto engine = sampling::make_engine(seed);

        return std::make_tuple(sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{4}, engine),
                               sampling::make_n_elements_from_interval<std::size_t>(3, {0, 50}, engine),
                               sampling::select_random_sample(data.begin(), data.end(), 2, engine),
                               sampling::select_n_random_samples(data.begin(), data.end(), 2, 3, engine),
                               sampling::select_n_random_samples_from_indices(indices.begin(),
                                                                              indices.begin() + 5,
                                                                              data.begin(),
                                                                              data.end(),
                                                                              2,
                                                                              2,
                                                                              engine),
                               sampling::init_spatial_uniform(data.begin(), data.end(), 2, 4, engine),
                               sampling::init_uniform(data.begin(), data.end(), 2, 2, engine));
    };
    const auto first = draw_all(42);
    // draws from the thread's engine in between do not reach a seeded draw
    EXPECT_EQ(sampling::select_n_elements(indices.begin(), indices.end(), std::size_t{4}).size(), 4u);

    EXPECT_EQ(draw_all(42), first);
    EXPECT_NE(draw_all(43), first);
}

}  // namespace
