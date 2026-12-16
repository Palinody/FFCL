#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/random/Sampling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {

namespace sampling = ffcl::common::math::random;

TEST(SamplingTest, SelectNElementsReturnsRequestedCount) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    const auto selection = sampling::select_n_elements(indices, std::size_t{4});

    EXPECT_EQ(selection.size(), 4u);
}

TEST(SamplingTest, SelectNElementsReturnsDistinctIndices) {
    auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    const auto selection = sampling::select_n_elements(indices, std::size_t{5});

    const auto distinct = std::unordered_set<std::size_t>(selection.begin(), selection.end());

    EXPECT_EQ(distinct.size(), selection.size()) << "the selection contains duplicates";
}

TEST(SamplingTest, SelectNElementsOnlyReturnsValuesFromTheRange) {
    auto indices = std::vector<std::size_t>{10, 11, 12, 13, 14};

    const auto selection = sampling::select_n_elements(indices, std::size_t{3});

    for (const auto& value : selection) {
        EXPECT_GE(value, 10u);
        EXPECT_LE(value, 14u);
    }
}

// Drawing more distinct elements than there are was only an assert, compiled out of a release build: the partial
// Fisher-Yates shuffle then read and wrote past the end of the candidates (AddressSanitizer:
// heap-buffer-overflow in select_n_elements). It is an argument error, as is a reversed interval.
TEST(SamplingTest, DrawingMoreDistinctElementsThanThereAreIsRejected) {
    const auto indices = std::vector<std::size_t>{0, 1, 2, 3};
    EXPECT_THROW(sampling::select_n_elements(indices, std::size_t{5}), std::invalid_argument);
    EXPECT_EQ(sampling::select_n_elements(indices, std::size_t{4}).size(), 4u);

    EXPECT_THROW(sampling::make_n_elements_from_interval<std::size_t>(5, {0, 4}), std::invalid_argument);
    EXPECT_THROW(sampling::make_n_elements_from_interval<int>(1, {4, 0}), std::invalid_argument);
    EXPECT_EQ(sampling::make_n_elements_from_interval<std::size_t>(4, {0, 4}).size(), 4u);
}

// The draw from a subset of the samples returns `n_choices` distinct samples among the listed indices, clipped to
// their number.
TEST(SamplingTest, SelectNRandomSamplesFromIndicesDrawsAmongTheIndices) {
    const auto data    = std::vector<float>{0, 0, 1, 1, 5, 5, 7, 7};
    const auto indices = std::vector<std::size_t>{0, 2, 3};
    // the first coordinate of the samples 0, 2 and 3
    const auto indexed_values = std::vector<float>{0, 5, 7};

    for (const std::size_t n_choices : {std::size_t{1}, std::size_t{3}, std::size_t{5}}) {
        const auto selection = sampling::select_n_random_samples_from_indices(std::span<const std::size_t>(indices),
                                                                              ffcl::make_samples_view(data, 2),
                                                                              n_choices);

        const auto n_selected = std::min<std::size_t>(n_choices, 3);
        ASSERT_EQ(selection.size(), 2 * n_selected) << "n_choices " << n_choices;

        auto first_coordinates = std::unordered_set<float>{};
        for (std::size_t row = 0; row < n_selected; ++row) {
            EXPECT_EQ(selection[2 * row], selection[2 * row + 1]);
            EXPECT_NE(std::ranges::find(indexed_values, selection[2 * row]), indexed_values.end())
                << "sample " << selection[2 * row] << " is not one of the indices";
            first_coordinates.insert(selection[2 * row]);
        }
        EXPECT_EQ(first_coordinates.size(), n_selected) << "the selection repeats a sample";
    }
}

// The spatial uniform start draws each coordinate from the [min, max] of its feature. A maximum that starts at
// numeric_limits::min(), the smallest positive float, puts the box of samples whose values are all negative up to 0.
TEST(SamplingTest, SpatialUniformStaysInsideTheBoundingBoxOfNegativeSamples) {
    const auto data = std::vector<float>{-10, -10, -5, -5, -7, -8, -6, -9};

    const auto centroids = sampling::init_spatial_uniform(ffcl::make_samples_view(data, 2), 64);

    ASSERT_EQ(centroids.size(), 128u);
    for (const auto value : centroids) {
        EXPECT_GE(value, -10.0f);
        EXPECT_LE(value, -5.0f);
    }
}

// Every draw takes an engine: two engines with the same seed draw the same selection, whatever was drawn from the
// calling thread's engine in between.
TEST(SamplingTest, EngineSeededDrawsAreReproducible) {
    const auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const auto data    = std::vector<float>{0, 0, 1, 1, 5, 5, 7, 7, -2, 3};
    const auto samples = ffcl::make_samples_view(data, 2);

    const auto draw_all = [&](std::uint64_t seed) {
        auto engine = sampling::make_engine(seed);

        return std::tuple{sampling::select_n_elements(indices, std::size_t{4}, engine),
                          sampling::make_n_elements_from_interval<std::size_t>(3, {0, 50}, engine),
                          sampling::select_random_sample(samples, engine),
                          sampling::select_n_random_samples(samples, 3, engine),
                          sampling::select_n_random_samples_from_indices(std::span<const std::size_t>(indices).first(5),
                                                                         samples,
                                                                         2,
                                                                         engine),
                          sampling::init_spatial_uniform(samples, 4, engine),
                          sampling::init_uniform(samples, 2, engine)};
    };
    const auto first = draw_all(42);
    // draws from the thread's engine in between do not reach a seeded draw
    EXPECT_EQ(sampling::select_n_elements(indices, std::size_t{4}).size(), 4u);

    EXPECT_EQ(draw_all(42), first);
    EXPECT_NE(draw_all(43), first);
}

}  // namespace
