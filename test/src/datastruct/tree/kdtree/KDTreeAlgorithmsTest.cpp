#include "ffcl/datastruct/tree/kdtree/KDTreeAlgorithms.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"

#include "Range2DBaseFixture.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

template <typename SampleType>
class KDTreeAlgorithmsTestFixture : public Range2DBaseFixture<SampleType> {
  public:
    void SetUp() override {
        if constexpr (std::is_unsigned_v<SampleType>) {
            lower_bound_ = 0;
            upper_bound_ = 1;
        } else {
            lower_bound_ = -1;
            upper_bound_ = 1;
        }
        min_n_samples_  = 1;
        max_n_samples_  = 10;
        n_features_     = 3;
        n_random_tests_ = 10;
    }

  protected:
    SampleType  lower_bound_;
    SampleType  upper_bound_;
    std::size_t min_n_samples_;
    std::size_t max_n_samples_;
    std::size_t n_features_;
    std::size_t n_random_tests_;
};

using DataTypes = ::testing::Types<int, std::size_t, float, double>;
TYPED_TEST_SUITE(KDTreeAlgorithmsTestFixture, DataTypes);

// The tight segment of every feature is the column's extent, over every sample or over a selection of them.
TYPED_TEST(KDTreeAlgorithmsTestFixture, TightSegmentsAndBoxesAreTheColumnExtents) {
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                const auto data =
                    this->generate_random_uniform_vector(samples, features, this->lower_bound_, this->upper_bound_);
                const auto view    = ffcl::make_samples_view(data, features);
                const auto indices = this->generate_indices(samples);

                const auto box_from_samples = ffcl::datastruct::bounds::make_tight_bound(view);
                const auto box_from_indices =
                    ffcl::datastruct::bounds::make_tight_bound(std::span<const std::size_t>(indices), view);

                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    const auto column     = this->get_column(view, feature_index);
                    const auto target_min = *std::ranges::min_element(column);
                    const auto target_max = *std::ranges::max_element(column);

                    const auto segment = ffcl::datastruct::bounds::make_tight_segment(view, feature_index);
                    ASSERT_EQ(segment.lower_bound(), target_min);
                    ASSERT_EQ(segment.upper_bound(), target_max);

                    ASSERT_EQ(box_from_samples[feature_index], segment);
                    ASSERT_EQ(box_from_indices[feature_index], segment);
                }
            }
        }
    }
}

// The median split puts the median of the axis at the pivot, keeps it as the last element of the left side and
// leaves a valid partition around it.
TYPED_TEST(KDTreeAlgorithmsTestFixture, QuickselectMedianSplitsAroundTheMedian) {
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    const auto ascending = this->generate_ascending_elements_array(samples * features);
                    const auto shuffled  = this->shuffle_by_row(ascending, features);
                    const auto view      = ffcl::make_samples_view(shuffled, features);

                    auto data_indices = this->generate_indices(samples);

                    const auto split = ffcl::datastruct::kdtree::algorithms::quickselect_median(std::span(data_indices),
                                                                                                view,
                                                                                                feature_index);

                    // the values are distinct, so the pivot is the median position (left rounding)
                    const auto median_position = (samples - 1) / 2;
                    ASSERT_EQ(split.pivot_position, median_position);
                    ASSERT_EQ(split.pivot.size(), 1u);
                    ASSERT_EQ(split.left.size(), median_position + 1);
                    ASSERT_EQ(split.left.back(), split.pivot[0]);
                    ASSERT_EQ(split.left.size() + split.right.size(), samples);

                    // the pivot sample is the median row of the ascending data
                    for (std::size_t f = 0; f < features; ++f) {
                        ASSERT_EQ(ffcl::element(view, static_cast<std::size_t>(split.pivot[0]), f),
                                  ascending[median_position * features + f]);
                    }
                    ASSERT_FALSE(this->is_pivot_faulty(std::span<const std::size_t>(data_indices),
                                                       view,
                                                       split.pivot_position,
                                                       feature_index)
                                     .has_value());
                }
            }
        }
    }
}

// The midpoint split keeps the same convention: the pivot is the largest key of the left side and neither side is
// empty. Every key on the right is strictly greater when the midpoint splits; when it cannot (no extent, or one
// side would be empty) the rule falls back to the median split, whose right side is only greater or equal.
TYPED_TEST(KDTreeAlgorithmsTestFixture, MidpointSplitKeepsTheConvention) {
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = 3; samples <= this->max_n_samples_; ++samples) {
            const auto data = this->generate_random_uniform_vector(samples, 2, this->lower_bound_, this->upper_bound_);
            const auto view = ffcl::make_samples_view(data, 2);
            auto       indices = this->generate_indices(samples);

            const auto split = ffcl::datastruct::kdtree::algorithms::midpoint_range(std::span(indices), view, 0);

            ASSERT_FALSE(split.left.empty());
            ASSERT_EQ(split.left.back(), split.pivot[0]);
            ASSERT_EQ(split.left.size() + split.right.size(), samples);

            const auto pivot_value = ffcl::element(view, static_cast<std::size_t>(split.pivot[0]), std::size_t{0});
            for (const auto index : split.left) {
                ASSERT_LE(ffcl::element(view, static_cast<std::size_t>(index), std::size_t{0}), pivot_value);
            }
            for (const auto index : split.right) {
                ASSERT_GE(ffcl::element(view, static_cast<std::size_t>(index), std::size_t{0}), pivot_value);
            }
        }
    }
}

// A node holding exactly two samples picks its split axis from its own two samples, not from the whole dataset.
TYPED_TEST(KDTreeAlgorithmsTestFixture, TwoSampleNodeSelectsItsOwnSpreadAxis) {
    using SampleType = TypeParam;

    // wide on the first axis, narrow on the second: a box of the whole dataset would answer 0
    const auto samples = std::vector<SampleType>{0, 0, 0, 1, 100, 0, 100, 1};
    // the node holds the two samples that differ on the second axis only
    const auto indices = std::vector<std::size_t>{0, 1};
    const auto mask    = std::vector<std::size_t>{0, 1};

    const auto view = ffcl::make_samples_view(samples, 2);

    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_largest_variance_axis(std::span<const std::size_t>(indices),
                                                                                 view,
                                                                                 /*n_samples_rate=*/0.1),
              1u);
    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_largest_variance_axis(std::span<const std::size_t>(indices),
                                                                                 view,
                                                                                 /*n_samples_rate=*/0.1,
                                                                                 mask),
              1u);
}

// The longest axis of a box, with and without a mask, on an owning box and on its span view.
TEST(KDTreeAlgorithmsTest, LongestAxisOfABox) {
    using Segment   = ffcl::datastruct::bounds::Segment<float>;
    const auto box  = std::array<Segment, 3>{Segment{0, 1}, Segment{0, 5}, Segment{0, 3}};
    const auto mask = std::vector<std::size_t>{0, 2};

    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(box), 1u);
    EXPECT_EQ(
        ffcl::datastruct::kdtree::algorithms::select_longest_axis(ffcl::datastruct::bounds::BoxView<float, 3>(box)),
        1u);
    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(box, mask), 2u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
