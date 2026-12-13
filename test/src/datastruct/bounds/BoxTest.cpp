#include "ffcl/datastruct/bounds/Box.hpp"
#include "ffcl/common/Views.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numeric>
#include <span>
#include <vector>

namespace {

namespace bounds = ffcl::datastruct::bounds;

using Segment = bounds::Segment<float>;

// 4 samples, 2 features:  x in [0, 3], y in [-1, 2]
const std::vector<float> kData = {
    0.0f,
    -1.0f,  // sample 0
    3.0f,
    2.0f,  // sample 1
    1.0f,
    0.5f,  // sample 2
    2.0f,
    1.0f,  // sample 3
};

TEST(BoxTest, TightSegmentOfEveryFeature) {
    const auto samples = ffcl::make_samples_view(kData, 2);

    const auto segment_x = bounds::make_tight_segment(samples, 0);
    const auto segment_y = bounds::make_tight_segment(samples, 1);

    EXPECT_FLOAT_EQ(segment_x.lower_bound(), 0.0f);
    EXPECT_FLOAT_EQ(segment_x.upper_bound(), 3.0f);
    EXPECT_FLOAT_EQ(segment_y.lower_bound(), -1.0f);
    EXPECT_FLOAT_EQ(segment_y.upper_bound(), 2.0f);
}

// Restricting to a subset of the indices produces a segment that covers only that subset.
TEST(BoxTest, TightSegmentOverASubsetOfIndices) {
    const auto indices = std::vector<std::size_t>{2, 3};  // x in [1, 2]
    const auto segment =
        bounds::make_tight_segment(std::span<const std::size_t>(indices), ffcl::make_samples_view(kData, 2), 0);

    EXPECT_FLOAT_EQ(segment.lower_bound(), 1.0f);
    EXPECT_FLOAT_EQ(segment.upper_bound(), 2.0f);
}

// The whole-dataset and the index forms agree, and so do a run-time and a compile-time feature count.
TEST(BoxTest, TightBoundAgreesForEverySelectionAndExtent) {
    auto indices = std::vector<std::size_t>(kData.size() / 2);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    const auto dynamic = ffcl::make_samples_view(kData, 2);
    const auto fixed   = ffcl::make_samples_view<2>(kData);

    const auto from_samples = bounds::make_tight_bound(dynamic);
    const auto from_indices = bounds::make_tight_bound(std::span<const std::size_t>(indices), dynamic);
    const auto from_static  = bounds::make_tight_bound(fixed);

    static_assert(std::same_as<std::remove_cvref_t<decltype(from_samples)>, std::vector<Segment>>);
    static_assert(std::same_as<std::remove_cvref_t<decltype(from_static)>, std::array<Segment, 2>>);

    for (std::size_t feature_index = 0; feature_index < 2; ++feature_index) {
        EXPECT_EQ(from_samples[feature_index], from_indices[feature_index]);
        EXPECT_EQ(from_samples[feature_index], from_static[feature_index]);
    }
}

TEST(BoxTest, TightBoundCoversEverySample) {
    const auto samples = ffcl::make_samples_view(kData, 2);
    const auto box     = bounds::make_tight_bound(samples);

    for (std::size_t sample_index = 0; sample_index < ffcl::n_samples(samples); ++sample_index) {
        for (std::size_t feature_index = 0; feature_index < 2; ++feature_index) {
            EXPECT_TRUE(box[feature_index].contains_value(ffcl::element(samples, sample_index, feature_index)));
        }
    }
    // the box is [0, 3] x [-1, 2]: the diagonal is sqrt(18)
    EXPECT_NEAR(bounds::box_diameter(box), std::sqrt(18.0f), 1e-5f);
}

// The box-to-box and point-to-box gaps, on owning boxes and on span views of them.
TEST(BoxTest, BoxDistances) {
    const auto first  = std::vector<Segment>{Segment{0.0F, 1.0F}, Segment{0.0F, 1.0F}};
    const auto second = std::array<Segment, 2>{Segment{3.0F, 4.0F}, Segment{0.5F, 1.5F}};

    // the gap is 2 on the first feature and 0 on the second
    EXPECT_FLOAT_EQ(bounds::squared_min_distance(first, second), 4.0F);
    EXPECT_FLOAT_EQ(bounds::squared_min_distance(bounds::BoxView<float>(first), bounds::BoxView<float, 2>(second)),
                    4.0F);

    // the diagonal of the first box is sqrt(2)
    EXPECT_FLOAT_EQ(bounds::box_diameter(first), std::sqrt(2.0F));

    // a point inside the box is at distance zero, a point outside at the gap
    const auto inside  = std::array<float, 2>{0.5F, 0.5F};
    const auto outside = std::array<float, 2>{3.0F, 0.5F};
    EXPECT_FLOAT_EQ(bounds::squared_min_distance(inside, first), 0.0F);
    EXPECT_FLOAT_EQ(bounds::squared_min_distance(outside, first), 4.0F);
}

TEST(BoxTest, SegmentGap) {
    EXPECT_FLOAT_EQ(bounds::min_distance(Segment{0, 1}, Segment{0, 10}), 0.0F);
    EXPECT_FLOAT_EQ(bounds::min_distance(Segment{0, 1}, Segment{2, 2}), 1.0F);
    EXPECT_FLOAT_EQ(bounds::min_distance(Segment{5, 6}, Segment{2, 3}), 2.0F);
}

}  // namespace
